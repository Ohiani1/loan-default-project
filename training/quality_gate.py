"""Fail the build when a change would make the model worse.

Run: python -m training.quality_gate [--baseline FOLDER] [--summary FILE]

Everything is scored on the holdout (2015 loans), which must have been prepared.
  1. The committed champion reproduces the metrics on its card.
  2. It clears the fixed limits in config.yaml.
  3. It is not worse than the baseline: the champion on main.
  4. The code in this change, retrained, still makes a model as good as the champion.
"""

import argparse
import json
from pathlib import Path

import mlflow

from training.config import DEFAULT_CONFIG, ROOT, load_config
from training.data import load_metadata, load_split
from training.evaluate import ranking_metrics, threshold_metrics
from training.pipeline import build_pipeline
from training.schema import FEATURES, TARGET

CHAMPION = ROOT / "models" / "champion"


def score(model, threshold: float, holdout, cfg: dict) -> dict[str, float]:
    p, c = model.predict_proba(holdout[FEATURES])[:, 1], cfg["costs"]
    return {
        **ranking_metrics(holdout[TARGET], p),
        **threshold_metrics(
            holdout[TARGET], p, threshold, c["false_negative"], c["false_positive"]
        ),
    }


def load_export(folder: Path):
    card = json.loads((folder / "model_card.json").read_text())
    # Unpickling runs code, so CI only gives this job a read-only token.
    return mlflow.sklearn.load_model(str(folder / "model")), card


def run_gate(cfg: dict, champion_dir: Path, baseline_dir: Path | None = None) -> list[dict]:
    """Return one row per check: name, value, limit and whether it passed."""
    gate, metric = cfg["quality_gate"], cfg["metric"]
    train, holdout = load_split(cfg, "train"), load_split(cfg, "holdout")
    model, card = load_export(champion_dir)
    now = score(model, card["threshold"], holdout, cfg)
    checks = []

    def check(name: str, value, limit, passed: bool) -> None:
        checks.append({"check": name, "value": value, "limit": limit, "passed": bool(passed)})

    md5 = load_metadata(cfg)["raw_md5"]
    check(
        "Champion was trained on this data", card["data_md5"][:8], md5[:8], card["data_md5"] == md5
    )
    gap = abs(now[metric] - card["holdout_metrics"][metric])
    check(f"{metric} differs from the model card by", gap, "at most 0.0001", gap <= 1e-4)

    lift, cost = now["pr_auc_lift"], now["cost_vs_no_model"]
    low, high = gate["min_pr_auc_lift"], gate["max_cost_vs_no_model"]
    check("PR-AUC, as a multiple of guessing", lift, f"at least {low}", lift >= low)
    check("Cost, against the best no-model policy", cost, f"at most {high}", cost <= high)

    if baseline_dir:
        old, old_card = load_export(baseline_dir)
        floor = score(old, old_card["threshold"], holdout, cfg)[metric] - gate["max_drop"]
        check(
            f"Champion {metric}, against main",
            now[metric],
            f"at least {floor:.4f}",
            now[metric] >= floor,
        )

    kind = card["model_type"]
    if kind not in cfg["models"]:
        check("Champion's model type is still in config.yaml", kind, "present", False)
        return checks
    retrained = build_pipeline(cfg["models"][kind], cfg["seed"]).fit(train[FEATURES], train[TARGET])
    fresh = score(retrained, card["threshold"], holdout, cfg)[metric]
    floor = now[metric] - gate["max_drop"]
    check(
        f"{metric} after retraining with this code", fresh, f"at least {floor:.4f}", fresh >= floor
    )
    return checks


def as_markdown(checks: list[dict]) -> str:
    rows = []
    for c in checks:
        value = c["value"] if isinstance(c["value"], str) else f"{c['value']:.4f}"
        rows.append(f"| {'✅' if c['passed'] else '❌'} | {c['check']} | {value} | {c['limit']} |")
    head = ["### Model quality gate", "", "| | Check | Value | Limit |", "|---|---|---|---|"]
    return "\n".join([*head, *rows, ""])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--champion", type=Path, default=CHAMPION)
    ap.add_argument("--baseline", type=Path, help="the champion folder from main")
    ap.add_argument("--summary", help="also append the table to this file")
    args = ap.parse_args()
    results = run_gate(load_config(args.config), args.champion, args.baseline)
    table = as_markdown(results)
    print(table)
    if args.summary:
        with open(args.summary, "a") as f:
            f.write(table)
    failed = [c["check"] for c in results if not c["passed"]]
    if failed:
        raise SystemExit("The quality gate failed: " + "; ".join(failed))
