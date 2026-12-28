"""Model registry: register, promote, roll back and export.

  python -m training.registry list
  python -m training.registry promote VERSION
  python -m training.registry rollback [--to VERSION]
  python -m training.registry export models/champion

The alias "champion" marks the live version. The registered model's
champion_history tag lists every earlier champion, so rollback knows where to go.
"""

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from training.config import DEFAULT_CONFIG, load_config
from training.data import load_metadata, load_split
from training.evaluate import ranking_metrics
from training.schema import FEATURES, TARGET

CHAMPION = "champion"
HISTORY = "champion_history"


def client(cfg: dict) -> MlflowClient:
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    return MlflowClient()


def champion_version(cfg: dict) -> str | None:
    name = cfg["mlflow"]["registered_model"]
    try:
        # MLflow returns alias versions as strings or ints depending on the store.
        return str(client(cfg).get_registered_model(name).aliases[CHAMPION])
    except (KeyError, MlflowException):
        return None


def _history(cfg: dict) -> list[str]:
    tags = client(cfg).get_registered_model(cfg["mlflow"]["registered_model"]).tags
    return json.loads(tags.get(HISTORY, "[]"))


def _set_champion(cfg: dict, version: str, history: list[str]) -> None:
    c, name = client(cfg), cfg["mlflow"]["registered_model"]
    c.get_model_version(name, version)  # fail before changing anything
    c.set_registered_model_tag(name, HISTORY, json.dumps(history))
    c.set_registered_model_alias(name, CHAMPION, version)


def register(cfg: dict, result: dict, holdout_metrics: dict, data_tags: dict) -> str:
    c, name = client(cfg), cfg["mlflow"]["registered_model"]
    mv = mlflow.register_model(result["model_uri"], name)
    tags = {
        **data_tags,
        "candidate": result["name"],
        "threshold": repr(result["threshold"]),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "holdout_metrics": json.dumps(holdout_metrics),
    }
    for k, v in tags.items():
        c.set_model_version_tag(name, mv.version, k, str(v))
    return str(mv.version)


def load_version(cfg: dict, version: str):
    client(cfg)
    return mlflow.sklearn.load_model(f"models:/{cfg['mlflow']['registered_model']}/{version}")


def promote(cfg: dict, version: str, holdout=None) -> dict:
    """Make `version` champion only if it beats the current one on the holdout.

    Both are scored now, on the same rows, so a stored metric from older data
    can't decide it.
    """
    holdout = load_split(cfg, "holdout") if holdout is None else holdout

    def score(v: str) -> float:
        p = load_version(cfg, v).predict_proba(holdout[FEATURES])[:, 1]
        return ranking_metrics(holdout[TARGET], p)[cfg["metric"]]

    current, delta = champion_version(cfg), cfg["promotion"]["min_delta"]
    decision = {"version": version, "previous_champion": current, "min_delta": delta}
    if current == version:
        return {**decision, "promoted": False, "reason": "already champion"}

    decision["challenger"] = score(version)
    if current is None:
        promoted, reason = True, "no champion yet"
    else:
        decision["champion"] = score(current)
        gain = decision["challenger"] - decision["champion"]
        promoted = gain > delta
        reason = f"holdout {cfg['metric']} changed by {gain:+.4f}, needs more than +{delta}"
    if promoted:
        _set_champion(cfg, version, _history(cfg) + ([current] if current else []))
    client(cfg).set_model_version_tag(
        cfg["mlflow"]["registered_model"], version, "promotion", f"{promoted}: {reason}"
    )
    return {**decision, "promoted": promoted, "reason": reason}


def rollback(cfg: dict, to: str | None = None) -> dict:
    """Go back to the previous champion, or to an earlier champion named by `to`."""
    current, history = champion_version(cfg), _history(cfg)
    if not history:
        raise SystemExit("No earlier champion to roll back to.")
    target = to or history[-1]
    if target not in history:
        raise SystemExit(f"Version {target} was never champion. Earlier champions: {history}")
    last = len(history) - 1 - history[::-1].index(target)
    _set_champion(cfg, target, history[:last])
    return {"rolled_back_from": current, "champion": target}


def model_card(cfg: dict, version: str) -> dict:
    mv = client(cfg).get_model_version(cfg["mlflow"]["registered_model"], version)
    return {
        "name": mv.name,
        "version": str(mv.version),
        "run_id": mv.run_id,
        "model_type": mv.tags["candidate"],
        "trained_at": mv.tags["trained_at"],
        "threshold": float(mv.tags["threshold"]),
        "features": FEATURES,
        "data_md5": mv.tags["data_md5"],
        "train_months": mv.tags["train_months"],
        "holdout_months": mv.tags["holdout_months"],
        "holdout_metrics": json.loads(mv.tags["holdout_metrics"]),
    }


def write_reference(cfg: dict, out: Path, card: dict) -> None:
    """Save a sample of the model's training loans, which monitoring compares live data with.

    It sits next to the model, so a new champion or a rollback brings its own reference.
    """
    meta = load_metadata(cfg)
    months = meta["splits"]["train"]
    prepared = (meta["raw_md5"], f"{months['first_month']}..{months['last_month']}")
    if prepared != (card["data_md5"], card["train_months"]):
        raise SystemExit(
            f"Version {card['version']} was trained on other data than data/processed holds. "
            "Check out its data/manifest.yaml and config.yaml, and run training.data first."
        )
    train = load_split(cfg, "train")[FEATURES]
    rows = min(cfg["monitoring"]["reference_rows"], len(train))
    train.sample(rows, random_state=cfg["seed"]).to_parquet(out / "reference.parquet", index=False)


def export(cfg: dict, out: str | Path) -> dict:
    """Copy the champion into a folder that needs neither MLflow's database nor its server."""
    version = champion_version(cfg)
    if version is None:
        raise SystemExit("No champion to export.")
    out = Path(out)
    if out.exists():
        if not (out / "model_card.json").exists():
            raise SystemExit(f"{out} exists and is not an earlier export, so it was left alone.")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    uri = f"models:/{cfg['mlflow']['registered_model']}/{version}"
    mlflow.artifacts.download_artifacts(uri, dst_path=str(out / "model"))
    card = model_card(cfg, version)
    write_reference(cfg, out, card)
    (out / "model_card.json").write_text(json.dumps(card, indent=2))
    return card


def list_versions(cfg: dict) -> list[dict]:
    name, champ = cfg["mlflow"]["registered_model"], champion_version(cfg)
    rows = client(cfg).search_model_versions(f"name = '{name}'")
    return [
        {
            "version": str(v.version),
            "champion": str(v.version) == champ,
            "model_type": v.tags.get("candidate"),
            "trained_at": v.tags.get("trained_at"),
            "holdout_pr_auc": json.loads(v.tags.get("holdout_metrics", "{}")).get("pr_auc"),
            "promotion": v.tags.get("promotion"),
        }
        for v in sorted(rows, key=lambda v: int(v.version))
    ]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("promote").add_argument("version")
    sub.add_parser("rollback").add_argument("--to")
    sub.add_parser("export").add_argument("out")
    a = ap.parse_args()
    cfg = load_config(a.config)
    result = {
        "list": lambda: list_versions(cfg),
        "promote": lambda: promote(cfg, a.version),
        "rollback": lambda: rollback(cfg, a.to),
        "export": lambda: export(cfg, a.out),
    }[a.cmd]()
    print(json.dumps(result, indent=2))
