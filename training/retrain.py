"""Train on the pinned data and replace the committed champion only if the result beats it.

Run: python -m training.retrain [--out models/champion]

The registry on a CI machine starts empty, so the committed champion is registered first.
Promotion then follows the same rule as everywhere else, in training/registry.py.
Prints whether there is a new champion. Needs `python -m training.data` first.
"""

import argparse
import json
import logging
import tempfile
from pathlib import Path

import mlflow

from training import registry
from training.config import DEFAULT_CONFIG, ROOT, load_config
from training.quality_gate import load_export
from training.train import start_mlflow, train

CHAMPION = ROOT / "models" / "champion"


def register_committed(cfg: dict, folder: Path) -> dict:
    """Put the committed model in the registry as the champion to beat; return its card."""
    model, card = load_export(folder)
    start_mlflow(cfg)
    name = cfg["mlflow"]["registered_model"]
    with mlflow.start_run(run_name="committed champion"):
        info = mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
    version = mlflow.register_model(info.model_uri, name).version
    registry.client(cfg).set_registered_model_alias(name, registry.CHAMPION, version)
    return card


def retrain(cfg: dict, folder: Path) -> dict:
    """Return the promotion decision, and update `folder` if there is a new champion."""
    if registry.champion_version(cfg) is not None:
        raise SystemExit("This registry has a champion: use training.train and registry export.")
    old = register_committed(cfg, folder)
    decision = train(cfg)["promotion"]
    if decision["promoted"]:
        card = registry.export(cfg, folder)
        # This registry is thrown away, so continue the numbering from the committed card.
        # Every prediction is logged with its version, which must never mean two models.
        card["version"] = str(int(old["version"]) + 1)
        (folder / "model_card.json").write_text(json.dumps(card, indent=2))
        decision["new_version"] = card["version"]
    return decision


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=CHAMPION)
    args = ap.parse_args()
    config = load_config(args.config)
    with tempfile.TemporaryDirectory() as tmp:
        config["mlflow"] |= {"tracking_uri": f"sqlite:///{tmp}/mlflow.db", "artifact_root": tmp}
        print(json.dumps(retrain(config, args.out), indent=2))
