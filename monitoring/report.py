"""Compare the predictions the API logged with the champion's training data.

Run: python -m monitoring.report LOGS [--out FOLDER]

LOGS is a folder, or s3://bucket. Writes report.json, report.md, and current.parquet for
the Evidently page. Exits with 0 whatever it finds; monitoring/alert.py acts on it.
"""

import argparse
import json
import re
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import yaml

from monitoring.drift import outside_training, psi, typical
from serving.model import Champion
from serving.prediction_log import read_log
from training.config import ROOT
from training.schema import FEATURES

CONFIG = Path(__file__).with_name("config.yaml")
CHAMPION = ROOT / "models" / "champion"
SCORE = "default_probability"

KINDS = {
    "missing": "missing field",
    "extra_forbidden": "unexpected field",
    "greater_than_equal": "out of range",
    "less_than_equal": "out of range",
    "finite_number": "out of range",
    "literal_error": "unknown category",
    "json_invalid": "broken JSON",
}


def problem_kind(error: dict) -> str:
    # The API logs null as the text "None", and Pydantic reports it as a wrong type.
    if error["value"] == "None" and error["type"] not in ("missing", "extra_forbidden"):
        return "null"
    return KINDS.get(error["type"], "wrong type")


def field_name(field: str) -> str:
    """`loans.17.fico_n` and `fico_n` are the same field."""
    parts = field.split(".")
    name = (".".join(parts[2:]) or "loans") if parts[0] == "loans" else field
    # Callers choose the names of extra fields, and this ends up in a public issue.
    return re.sub(r"[^\w.-]", "?", name)[:60]


def check_drift(champion: Champion, reference: pd.DataFrame, log: pd.DataFrame, cfg: dict) -> dict:
    limits = cfg["drift"]
    result = {"loans": len(log), "min_loans": limits["min_rows"], "features": {}, "alerts": []}
    if len(log) < limits["min_rows"]:
        return {**result, "status": "not enough data"}

    pairs = {f: (reference[f], log[f"input.{f}"]) for f in FEATURES}
    # Scores from an older model would look like drift, so only the champion's count.
    scores = log.loc[log["model_version"] == champion.version, SCORE]
    if len(scores) >= limits["min_rows"]:
        expected = pd.Series(champion.score(reference[FEATURES].to_dict("records")))
        pairs[SCORE] = (expected, scores)
        result["declined"] = {
            "training": float((expected >= champion.threshold).mean()),
            "live": float((scores >= champion.threshold).mean()),
        }
    for name, (ref, live) in pairs.items():
        value, outside = psi(ref, live), outside_training(ref, live)
        level = next((k for k in ("alert", "warn") if value >= limits[k]), "ok")
        result["features"][name] = {
            "psi": value,
            "level": level,
            "outside_training": outside,
            "training": typical(ref),
            "live": typical(live),
        }
        if level == "alert":
            result["alerts"].append(
                f"`{name}` has drifted: PSI {value:.2f}, limit {limits['alert']} "
                f"({typical(ref)} in training, {typical(live)} now)"
            )
        if name != SCORE and outside >= cfg["quality"]["max_outside_training"]:
            result["alerts"].append(f"{outside:.1%} of `{name}` values were never seen in training")
    return {**result, "status": "alert" if result["alerts"] else "ok"}


def check_quality(log: pd.DataFrame, rejections: pd.DataFrame, cfg: dict) -> dict:
    limits = cfg["quality"]
    # A batch is one request, but has a log line for each loan.
    accepted = round(float((1 / log["batch_size"]).sum())) if len(log) else 0
    requests = accepted + len(rejections)
    problems = Counter()
    for errors in rejections["errors"] if len(rejections) else []:
        # Count requests, so one batch with 100 bad loans doesn't outweigh 99 good requests.
        problems.update({(problem_kind(e), field_name(e["field"])) for e in errors})
    result = {
        "requests": requests,
        "rejected": len(rejections),
        "rejected_share": len(rejections) / requests if requests else 0.0,
        "problems": [
            {"kind": kind, "field": field, "requests": n}
            for (kind, field), n in problems.most_common()
        ],
        "alerts": [],
    }
    if requests < limits["min_requests"]:
        return {**result, "status": "not enough data"}
    if result["rejected_share"] >= limits["max_rejected"]:
        worst = ", ".join(f"{p['kind']} in `{p['field']}`" for p in result["problems"][:3])
        result["alerts"].append(
            f"{result['rejected_share']:.1%} of requests were refused, "
            f"limit {limits['max_rejected']:.0%} (mostly {worst})"
        )
    return {**result, "status": "alert" if result["alerts"] else "ok"}


def build_report(
    source: str | Path, cfg: dict, champion_dir: Path = CHAMPION, now: datetime | None = None
) -> tuple[dict, pd.DataFrame]:
    """Return the report, and the live rows it is about."""
    now = now or datetime.now(UTC)
    since = (now - timedelta(days=cfg["window_days"] - 1)).date()
    champion = Champion(champion_dir)
    reference = pd.read_parquet(champion_dir / "reference.parquet")
    log = read_log(source, "predictions", since)
    drift = check_drift(champion, reference, log, cfg)
    quality = check_quality(log, read_log(source, "rejections", since), cfg)
    statuses = {drift["status"], quality["status"]}
    report = {
        # "ok" needs both checks to have run: silence must not look like health.
        "status": next(s for s in ("alert", "not enough data", "ok") if s in statuses),
        "alerts": drift["alerts"] + quality["alerts"],
        "created_at": now.isoformat(timespec="seconds"),
        "first_day": str(since),
        "last_day": str(now.date()),
        "model_version": champion.version,
        "trained_on": champion.card["train_months"],
        "drift": drift,
        "quality": quality,
    }
    live = log[[f"input.{f}" for f in FEATURES]] if len(log) else pd.DataFrame(columns=FEATURES)
    return report, live.set_axis(FEATURES, axis=1)


def as_markdown(report: dict) -> str:
    drift, quality = report["drift"], report["quality"]
    heading = {"alert": "🔴 Alert", "ok": "🟢 No alert", "not enough data": "⚪ Not enough data"}
    lines = [f"### {heading[report['status']]}", ""]
    lines += [f"- {a}" for a in report["alerts"]] + [""] * bool(report["alerts"])
    lines += [
        f"{report['first_day']} to {report['last_day']}, model version {report['model_version']}, "
        f"compared with its training data ({report['trained_on']}).",
        "",
        f"**Drift**, {drift['loans']:,} loans",
        "",
    ]
    if drift["features"]:
        mark = {"alert": "🔴", "warn": "🟡", "ok": "🟢"}
        lines += [
            "| | Feature | PSI | Training | Live | Never seen in training |",
            "|---|---|---|---|---|---|",
        ]
        ranked = sorted(drift["features"].items(), key=lambda x: -x[1]["psi"])
        lines += [
            f"| {mark[f['level']]} | `{name}` | {f['psi']:.3f} | {f['training']} | {f['live']} | "
            + ("" if name == SCORE else f"{f['outside_training']:.1%}")
            + " |"
            for name, f in ranked
        ]
        if "declined" in drift:
            d = drift["declined"]
            lines += ["", f"Declined: {d['training']:.1%} in training, {d['live']:.1%} now."]
    else:
        lines += [f"Not checked: it needs at least {drift['min_loans']:,} loans."]
    lines += [
        "",
        f"**Data quality**, {quality['requests']:,} requests, "
        f"{quality['rejected']:,} refused ({quality['rejected_share']:.1%})",
        "",
    ]
    if quality["problems"]:
        lines += ["| Problem | Field | Requests |", "|---|---|---|"]
        lines += [
            f"| {p['kind']} | `{p['field']}` | {p['requests']:,} |"
            for p in quality["problems"][:10]
        ]
    return "\n".join(lines) + "\n"


def write_report(source: str | Path, out: Path) -> dict:
    report, live = build_report(source, yaml.safe_load(CONFIG.read_text()))
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "report.md").write_text(as_markdown(report))
    live.to_parquet(out / "current.parquet", index=False)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("logs")
    ap.add_argument("--out", type=Path, default=Path("reports"))
    args = ap.parse_args()
    write_report(args.logs, args.out)
    print((args.out / "report.md").read_text())
