"""The API, run against a small model exported by the real registry code."""

import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from serving.app import create_app
from serving.model import Champion
from serving.prediction_log import read_log
from serving.schemas import EXAMPLE, MAX_BATCH
from training import registry
from training.data import load_split, prepare
from training.schema import CATEGORICAL, FEATURES, NUMERIC
from training.train import train


@pytest.fixture(scope="module")
def model_dir(cfg, tmp_path_factory):
    prepare(cfg)
    train(cfg)
    out = tmp_path_factory.mktemp("export") / "champion"
    registry.export(cfg, out)
    return out


@pytest.fixture
def log_dir(tmp_path):
    return tmp_path / "logs"


@pytest.fixture
def api(model_dir, log_dir):
    with TestClient(create_app(model_dir, log_dir)) as client:
        yield client


def problems(response) -> dict[str, str]:
    assert response.status_code == 422, response.text
    return {e["field"]: e["problem"] for e in response.json()["errors"]}


def test_predictions_match_the_model_trained(api, cfg, model_dir):
    """The API must give what the registry's model gives on the same rows."""
    loans = load_split(cfg, "live")[FEATURES].head(50)
    expected = registry.load_version(cfg, registry.champion_version(cfg)).predict_proba(loans)[:, 1]
    batch = api.post("/predict/batch", json={"loans": loans.to_dict("records")}).json()
    got = [p["default_probability"] for p in batch["predictions"]]
    assert got == pytest.approx(expected)
    one = api.post("/predict", json=loans.iloc[7].to_dict()).json()
    assert one["default_probability"] == pytest.approx(expected[7])


def test_threshold_comes_from_the_model_card(api, model_dir, tmp_path):
    p = api.post("/predict", json=EXAMPLE).json()["default_probability"]
    copy = tmp_path / "champion"
    shutil.copytree(model_dir, copy)
    card = json.loads((copy / "model_card.json").read_text())
    for threshold, decision in [(p, "decline"), (math.nextafter(p, 1), "approve")]:
        (copy / "model_card.json").write_text(json.dumps({**card, "threshold": threshold}))
        with TestClient(create_app(copy, tmp_path / "other")) as client:
            body = client.post("/predict", json=EXAMPLE).json()
        assert (body["decision"], body["threshold"]) == (decision, threshold)


def test_health_and_model_info(api, model_dir):
    card = json.loads((model_dir / "model_card.json").read_text())
    assert api.get("/health").json() == {"status": "ok", "model_version": card["version"]}
    info = api.get("/model-info").json()
    assert info["version"] == card["version"]
    assert info["holdout_metrics"] == card["holdout_metrics"]
    assert info["trained_at"][:19] == card["trained_at"][:19]


@pytest.mark.parametrize("name", FEATURES)
def test_missing_and_null_fields_are_named(api, name):
    without = {k: v for k, v in EXAMPLE.items() if k != name}
    assert problems(api.post("/predict", json=without)) == {name: "Field required"}
    assert list(problems(api.post("/predict", json={**EXAMPLE, name: None}))) == [name]


@pytest.mark.parametrize("name", NUMERIC)
def test_numeric_limits(api, name):
    f = NUMERIC[name]
    for ok in (f.min, f.max):
        assert api.post("/predict", json={**EXAMPLE, name: ok}).status_code == 200
    for bad in (f.min - 1, f.max + 1, str(f.min), True):
        assert list(problems(api.post("/predict", json={**EXAMPLE, name: bad}))) == [name]


@pytest.mark.parametrize("name", CATEGORICAL)
def test_unknown_category_lists_the_allowed_values(api, name):
    problem = problems(api.post("/predict", json={**EXAMPLE, name: "spaceship"}))[name]
    assert CATEGORICAL[name].values[0] in problem


@pytest.mark.parametrize("value", ["NaN", "Infinity", "1e999"])
def test_non_finite_numbers_are_rejected(api, value):
    body = json.dumps(EXAMPLE).replace("16.8", value)
    r = api.post("/predict", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422, r.text


def test_unknown_field_and_broken_json(api):
    assert "zip_code" in problems(api.post("/predict", json={**EXAMPLE, "zip_code": "940xx"}))
    r = api.post("/predict", content="{oops", headers={"content-type": "application/json"})
    assert "body" in problems(r)


def test_one_bad_loan_rejects_the_batch_and_says_which(api, log_dir):
    loans = [EXAMPLE, EXAMPLE, {**EXAMPLE, "fico_n": 9000}]
    assert list(problems(api.post("/predict/batch", json={"loans": loans}))) == ["loans.2.fico_n"]
    assert read_log(log_dir).empty


def test_batch_size_limits(api):
    assert "loans" in problems(api.post("/predict/batch", json={"loans": []}))
    too_many = [EXAMPLE] * (MAX_BATCH + 1)
    assert "loans" in problems(api.post("/predict/batch", json={"loans": too_many}))
    r = api.post("/predict/batch", json={"loans": too_many[1:]})
    assert len(r.json()["predictions"]) == MAX_BATCH


def test_every_prediction_is_logged(api, log_dir):
    one = api.post("/predict", json=EXAMPLE).json()
    api.post("/predict/batch", json={"loans": [EXAMPLE, {**EXAMPLE, "fico_n": 800}]})
    df = read_log(log_dir)
    assert len(df) == 3 and df["prediction_id"].is_unique
    first = df.iloc[0]
    for key, value in one.items():
        assert first[key] == value
    assert {f: first[f"input.{f}"] for f in FEATURES} == EXAMPLE
    assert first["latency_ms"] > 0
    assert df["batch_size"].tolist() == [1, 2, 2]


def test_rejections_are_logged_for_data_quality(api, log_dir):
    api.post("/predict", json={**EXAMPLE, "dti_n": None, "fico_n": 9000})
    row = read_log(log_dir, "rejections").iloc[0]
    assert row["error_count"] == 2
    assert {(e["field"], e["value"]) for e in row["errors"]} == {
        ("dti_n", "None"),
        ("fico_n", "9000"),
    }


def test_parallel_requests_agree_and_all_reach_the_log(api, log_dir):
    loans = [{**EXAMPLE, "fico_n": 600 + i} for i in range(100)]
    batch = api.post("/predict/batch", json={"loans": loans}).json()["predictions"]
    with ThreadPoolExecutor(16) as pool:
        single = list(pool.map(lambda x: api.post("/predict", json=x).json(), loans))
    assert [p["default_probability"] for p in single] == pytest.approx(
        [p["default_probability"] for p in batch]
    )
    assert len(read_log(log_dir)) == 200


def test_log_failure_does_not_stop_predictions(api, log_dir):
    shutil.rmtree(log_dir)
    assert api.post("/predict", json=EXAMPLE).status_code == 200
    assert 'log_write_failures_total{kind="predictions"}' in api.get("/metrics").text


def test_metrics_count_requests_by_route(api):
    api.post("/predict", json=EXAMPLE)
    api.get("/no-such-page")
    text = api.get("/metrics").text
    assert 'http_request_duration_seconds_count{path="/predict",status="200"}' in text
    assert "no-such-page" not in text


def test_startup_fails_without_a_usable_model(model_dir, tmp_path):
    with pytest.raises(FileNotFoundError), TestClient(create_app(tmp_path, tmp_path)):
        pass
    copy = tmp_path / "champion"
    shutil.copytree(model_dir, copy)
    card = json.loads((copy / "model_card.json").read_text())
    (copy / "model_card.json").write_text(json.dumps({**card, "features": FEATURES[::-1]}))
    with pytest.raises(ValueError, match="contract"):
        Champion(copy)


def test_api_key_protects_scoring_only(model_dir, log_dir, monkeypatch):
    monkeypatch.setenv("API_KEY", "right")
    with TestClient(create_app(model_dir, log_dir)) as client:
        for path, body in [("/predict", EXAMPLE), ("/predict/batch", {"loans": [EXAMPLE]})]:
            assert client.post(path, json=body).status_code == 401
            assert client.post(path, json=body, headers={"X-API-Key": "wrong"}).status_code == 401
            assert client.post(path, json=body, headers={"X-API-Key": "right"}).status_code == 200
        # Bad requests without a key must not reach the rejection log.
        assert client.post("/predict", content="{oops").status_code == 401
        assert client.post("/predict", json={}).status_code == 401
        assert read_log(log_dir, "rejections").empty
        for path in ("/health", "/model-info", "/"):
            assert client.get(path).status_code == 200


def test_blank_api_key_stops_startup(model_dir, log_dir, monkeypatch):
    monkeypatch.setenv("API_KEY", " ")
    with pytest.raises(ValueError, match="API_KEY"), TestClient(create_app(model_dir, log_dir)):
        pass
