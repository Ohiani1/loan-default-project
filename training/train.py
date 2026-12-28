"""Compare the configured models, register the best one and try to promote it.

Run: python -m training.train

Models are compared by cross-validation on the training period only. The
holdout is scored once, for the winner, and decides promotion.
"""

import argparse
import json
import logging

import mlflow
import numpy as np
from mlflow.models import infer_signature

from training import registry
from training.config import DEFAULT_CONFIG, load_config
from training.data import load_metadata, load_split
from training.evaluate import best_threshold, cross_validate, ranking_metrics, threshold_metrics
from training.pipeline import build_pipeline
from training.schema import FEATURES, TARGET

log = logging.getLogger(__name__)


def start_mlflow(cfg: dict) -> None:
    ml = cfg["mlflow"]
    mlflow.set_tracking_uri(ml["tracking_uri"])
    if mlflow.get_experiment_by_name(ml["experiment"]) is None:
        mlflow.create_experiment(ml["experiment"], artifact_location=ml["artifact_root"])
    mlflow.set_experiment(ml["experiment"])


def run_candidate(name: str, model_cfg: dict, train, cfg: dict, data_tags: dict) -> dict:
    costs = cfg["costs"]
    with mlflow.start_run(run_name=name, nested=True) as run:
        mlflow.set_tags({**data_tags, "candidate": name})
        mlflow.log_params({"model_type": model_cfg["type"], "seed": cfg["seed"]})
        mlflow.log_params(model_cfg.get("params") or {})

        folds, y_oof, p_oof = cross_validate(
            lambda: build_pipeline(model_cfg, cfg["seed"]),
            train,
            FEATURES,
            TARGET,
            cfg["split"]["cv_folds"],
        )
        for i, fold in enumerate(folds):
            mlflow.log_metrics({f"fold_{k}": v for k, v in fold.items()}, step=i)
        cv = {f"cv_{k}": float(np.mean([f[k] for f in folds])) for k in folds[0]}
        cv["cv_pr_auc_std"] = float(np.std([f["pr_auc"] for f in folds]))

        threshold = best_threshold(y_oof, p_oof, costs["false_negative"], costs["false_positive"])
        at = threshold_metrics(
            y_oof, p_oof, threshold, costs["false_negative"], costs["false_positive"]
        )
        mlflow.log_metrics({**cv, **{f"oof_{k}": v for k, v in at.items()}})
        mlflow.log_param("threshold", threshold)

        model = build_pipeline(model_cfg, cfg["seed"]).fit(train[FEATURES], train[TARGET])
        example = train[FEATURES].head(5)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(example, model.predict_proba(example)[:, 1]),
            input_example=example,
            pyfunc_predict_fn="predict_proba",
            serialization_format="cloudpickle",
        )
    log.info("%s: CV PR-AUC %.4f (sd %.4f)", name, cv["cv_pr_auc"], cv["cv_pr_auc_std"])
    return {
        "name": name,
        "run_id": run.info.run_id,
        "model_uri": info.model_uri,
        "model": model,
        "threshold": threshold,
        "cv": cv,
        "oof": (y_oof, p_oof),
    }


def cost_sensitivity(result: dict, holdout, p_holdout, cfg: dict) -> dict:
    """How the policy changes if a missed default costs more or less than assumed."""
    fp = cfg["costs"]["false_positive"]
    table = {}
    for fn in cfg["costs"]["sensitivity"]:
        t = best_threshold(*result["oof"], fn, fp)
        table[f"fn_cost_{fn:g}"] = {
            "threshold": t,
            **threshold_metrics(holdout[TARGET], p_holdout, t, fn, fp),
        }
    return table


def train(cfg: dict) -> dict:
    start_mlflow(cfg)
    meta = load_metadata(cfg)
    train_df, holdout = load_split(cfg, "train"), load_split(cfg, "holdout")
    data_tags = {
        "data_md5": meta["raw_md5"],
        "train_rows": meta["splits"]["train"]["rows"],
        "train_months": f"{meta['splits']['train']['first_month']}.."
        f"{meta['splits']['train']['last_month']}",
        "holdout_months": f"{meta['splits']['holdout']['first_month']}.."
        f"{meta['splits']['holdout']['last_month']}",
    }

    with mlflow.start_run(run_name="comparison"):
        mlflow.set_tags(data_tags)
        mlflow.log_dict(cfg, "config.json")
        mlflow.log_dict(meta, "data.json")

        results = [
            run_candidate(name, m, train_df, cfg, data_tags) for name, m in cfg["models"].items()
        ]
        metric = f"cv_{cfg['metric']}"
        selectable = [r for r in results if cfg["models"][r["name"]].get("selectable", True)]
        best = max(selectable, key=lambda r: r["cv"][metric])

        p = best["model"].predict_proba(holdout[FEATURES])[:, 1]
        c = cfg["costs"]
        holdout_metrics = {
            **ranking_metrics(holdout[TARGET], p),
            **threshold_metrics(
                holdout[TARGET], p, best["threshold"], c["false_negative"], c["false_positive"]
            ),
        }
        mlflow.log_param("winner", best["name"])
        mlflow.log_metrics({f"holdout_{k}": v for k, v in holdout_metrics.items()})
        mlflow.log_metrics(
            {f"holdout_{k}": v for k, v in holdout_metrics.items()}, run_id=best["run_id"]
        )

        version = registry.register(cfg, best, holdout_metrics, data_tags)
        decision = registry.promote(cfg, version, holdout)
        report = {
            "data": meta,
            "comparison": {r["name"]: {**r["cv"], "threshold": r["threshold"]} for r in results},
            "winner": best["name"],
            "holdout": holdout_metrics,
            "cost_sensitivity": cost_sensitivity(best, holdout, p, cfg),
            "promotion": decision,
        }
        mlflow.log_dict(report, "report.json")
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--report", help="also write the report to this JSON file")
    args = ap.parse_args()
    text = json.dumps(train(load_config(args.config)), indent=2)
    if args.report:
        with open(args.report, "w") as f:
            f.write(text + "\n")
    print(text)
