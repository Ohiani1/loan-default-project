"""Load the config file and resolve its paths against the project root."""

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for key in ("manifest", "raw_dir", "processed_dir"):
        cfg["data"][key] = str(ROOT / cfg["data"][key])

    ml = cfg["mlflow"]
    uri = os.environ.get("MLFLOW_TRACKING_URI", ml["tracking_uri"])
    prefix = "sqlite:///"
    if uri.startswith(prefix) and not uri.startswith(prefix + "/"):
        uri = f"{prefix}{ROOT / uri.removeprefix(prefix)}"
    ml["tracking_uri"] = uri
    root = os.environ.get("MLFLOW_ARTIFACT_ROOT", ml["artifact_root"])
    ml["artifact_root"] = root if "://" in root else str(ROOT / root)
    return cfg
