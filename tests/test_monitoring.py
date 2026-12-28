"""Drift, data quality and the alert, on predictions made by the real API code."""

import json
import threading
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from monitoring import alert
from monitoring.drift import outside_training, psi
from monitoring.drill import SCENARIOS, make_requests
from monitoring.report import CONFIG, as_markdown, build_report
from serving.app import create_app
from serving.schemas import EXAMPLE
from training import registry
from training.data import load_split, prepare
from training.train import train

LIMITS = yaml.safe_load(CONFIG.read_text())


@pytest.fixture(scope="module")
def champion(cfg, tmp_path_factory):
    prepare(cfg)
    train(cfg)
    out = tmp_path_factory.mktemp("export") / "champion"
    registry.export(cfg, out)
    return out


@pytest.fixture(scope="module")
def drill(cfg, champion, tmp_path_factory):
    """Run a scenario against the API, and return its report."""
    loans = load_split(cfg, "live").head(2000)

    def run(scenario: str) -> dict:
        logs = tmp_path_factory.mktemp(scenario)
        with TestClient(create_app(champion, logs)) as api:
            for batch in make_requests(loans, scenario):
                assert api.post("/predict/batch", json={"loans": batch}).status_code in (200, 422)
        return build_report(logs, LIMITS, champion)[0]

    return {s: run(s) for s in SCENARIOS}


def levels(report: dict) -> dict[str, str]:
    return {f: d["level"] for f, d in report["drift"]["features"].items()}


def test_unchanged_traffic_is_quiet(drill):
    assert drill["none"]["status"] == "ok", drill["none"]["alerts"]
    assert drill["none"]["alerts"] == []


@pytest.mark.parametrize("scenario", ["income_drop", "monthly_income"])
def test_a_shifted_feature_raises_the_alert_and_is_named(drill, scenario):
    report = drill[scenario]
    assert report["status"] == "alert"
    assert "`revenue` has drifted" in report["alerts"][0]
    # The other inputs did not change, so blaming them would send people the wrong way.
    drifted = {f for f, level in levels(report).items() if level == "alert"}
    assert drifted <= {"revenue", "default_probability"}
    assert report["quality"]["rejected"] == 0


def test_refused_requests_raise_the_alert_with_the_reason(drill):
    report = drill["bad_fields"]
    assert report["status"] == "alert" and report["drift"]["status"] == "ok"
    kinds = {(p["kind"], p["field"]) for p in report["quality"]["problems"]}
    assert kinds == {
        ("null", "dti_n"),
        ("missing field", "fico_n"),
        ("unexpected field", "fico"),
        ("out of range", "fico_n"),
    }


def test_psi_against_a_value_worked_out_by_hand():
    a, b = pd.Series(["x"] * 50 + ["y"] * 50), pd.Series(["x"] * 80 + ["y"] * 20)
    expected = 0.3 * np.log(0.8 / 0.5) + -0.3 * np.log(0.2 / 0.5)
    assert psi(a, b) == pytest.approx(expected)
    assert psi(a, a) == 0


def test_psi_sees_past_a_few_huge_incomes():
    """Equal-width bins put all but the outliers in one bin, and miss a 40% drop."""
    rng = np.random.default_rng(0)
    income = pd.Series(np.append(rng.lognormal(11, 0.5, 20_000), [7_500_000, 5_000_000]))
    lower = income * 0.6
    edges = np.histogram_bin_edges(np.append(income, lower), bins="sturges")
    a, b = (np.histogram(s, edges)[0] / len(s) for s in (income, lower))
    used = (a > 0) & (b > 0)
    assert ((b - a)[used] * np.log(b[used] / a[used])).sum() < 0.1
    assert psi(income, lower) > 0.5


def test_values_training_never_saw():
    assert outside_training(pd.Series([0.0, 40.0]), pd.Series([10.0, 41.0, 999.0, -1.0])) == 0.75
    assert outside_training(pd.Series(["CA"]), pd.Series(["CA", "IA"])) == 0.5
    # A category that is new must also count towards PSI, without dividing by zero.
    assert np.isfinite(psi(pd.Series(["CA"]), pd.Series(["CA", "IA"])))


def test_little_or_no_traffic_is_not_called_healthy(champion, tmp_path):
    assert build_report(tmp_path, LIMITS, champion)[0]["status"] == "not enough data"
    with TestClient(create_app(champion, tmp_path)) as api:
        api.post("/predict", json=EXAMPLE)
    report, live = build_report(tmp_path, LIMITS, champion)
    assert report["status"] == "not enough data" and len(live) == 1
    assert "needs at least 1,000 loans" in as_markdown(report)


def test_alert_fires_when_every_request_is_refused(champion, tmp_path):
    """No predictions at all, so a check of the predictions alone would see nothing."""
    with TestClient(create_app(champion, tmp_path)) as api:
        for _ in range(LIMITS["quality"]["min_requests"]):
            api.post("/predict", json={**EXAMPLE, "fico_n": None})
    report, _ = build_report(tmp_path, LIMITS, champion)
    assert report["status"] == "alert" and report["quality"]["rejected_share"] == 1


def test_only_the_window_counts(champion, drill, tmp_path):
    with TestClient(create_app(champion, tmp_path)) as api:
        api.post("/predict", json=EXAMPLE)
    for days, loans in [(LIMITS["window_days"] - 1, 1), (LIMITS["window_days"], 0)]:
        now = datetime.now(UTC) + timedelta(days=days)
        assert build_report(tmp_path, LIMITS, champion, now)[0]["drift"]["loans"] == loans


def test_field_names_from_callers_cannot_inject_markdown(champion, tmp_path):
    name = "x` @someone\n# [click](http://example.com) |"
    with TestClient(create_app(champion, tmp_path)) as api:
        for _ in range(100):
            api.post("/predict", json={**EXAMPLE, name: 1})
    report, _ = build_report(tmp_path, LIMITS, champion)
    for text in (as_markdown(report), *report["alerts"]):
        assert "@someone" not in text and "](http" not in text and "\n# " not in text


@pytest.fixture
def github(monkeypatch):
    """A stand-in for GitHub's issues API that keeps its issues in a list."""
    issues, comments = [], []

    class Handler(BaseHTTPRequestHandler):
        def answer(self):
            size = int(self.headers.get("content-length", 0))
            body = json.loads(self.rfile.read(size)) if size else {}
            path, _, query = self.path.removeprefix("/repos/me/repo/issues").partition("?")
            if self.command == "GET":
                label = query.split("labels=")[1]
                result = [i for i in issues if i["state"] == "open" and label in i["labels"]]
            elif path.endswith("/comments"):
                result = comments.append(body["body"])
            elif self.command == "PATCH":
                result = issues[int(path[1:]) - 1]
                result.update(body)
            else:
                number = len(issues) + 1
                result = {"number": number, "state": "open", "html_url": f"#{number}", **body}
                issues.append(result)
            data = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = do_PATCH = answer

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("GITHUB_API_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("GITHUB_REPOSITORY", "me/repo")
    monkeypatch.setenv("GITHUB_TOKEN", "test")
    monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
    yield issues, comments
    server.shutdown()


def test_one_issue_from_first_alert_to_recovery(drill, github):
    issues, comments = github

    def run(report, **kw):
        return alert.notify(report, as_markdown(report), **kw)

    bad, good = drill["income_drop"], drill["none"]
    assert run(good) == "Nothing to report" and issues == []
    assert run(bad) == "Opened #1"
    assert issues[0]["title"].startswith("Drift in revenue") and issues[0]["assignees"] == ["me"]
    assert run(drill["bad_fields"]) == "Updated #1"
    assert run({**good, "status": "not enough data"}) == "Nothing to report"
    assert issues[0]["state"] == "open"
    assert run(good) == "Closed #1"
    assert issues[0]["state"] == "closed" and len(comments) == 1
    assert run(bad) == "Opened #2"


def test_a_drill_never_touches_a_real_alert(drill, github):
    issues, _ = github
    bad, good = drill["income_drop"], drill["none"]
    alert.notify(bad, as_markdown(bad))
    assert alert.notify(good, as_markdown(good), drill="none") == "Nothing to report"
    assert alert.notify(bad, as_markdown(bad), drill="income_drop") == "Opened #2"
    assert issues[0]["state"] == "open"
    assert issues[1]["title"].startswith("[Drill]") and "This is a drill" in issues[1]["body"]
