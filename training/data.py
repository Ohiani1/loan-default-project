"""Download, verify, validate and split the data.

Run: python -m training.data
"""

import argparse
import hashlib
import json
import logging
import urllib.request
from pathlib import Path

import pandas as pd
import yaml

from training.config import DEFAULT_CONFIG, load_config
from training.schema import CATEGORICAL, DATE, FEATURES, NUMERIC, TARGET, TRAINING_SCHEMA

log = logging.getLogger(__name__)
SPLITS = ("train", "holdout", "live")


def file_md5(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def fetch_raw(cfg: dict) -> tuple[Path, dict]:
    """Return the raw file named by the manifest, downloading it if needed.

    Raises if the md5 differs, so a silently changed file can't be trained on.
    """
    manifest = yaml.safe_load(Path(cfg["data"]["manifest"]).read_text())
    path = Path(cfg["data"]["raw_dir"]) / manifest["filename"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("Downloading %s", manifest["url"])
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(manifest["url"], partial)
        partial.rename(path)
    md5 = file_md5(path)
    if md5 != manifest["md5"]:
        raise ValueError(f"{path.name}: md5 is {md5}, but the manifest says {manifest['md5']}")
    return path, manifest


def load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=[*FEATURES, DATE, TARGET], low_memory=False)
    df[DATE] = pd.to_datetime(df[DATE], format="%b-%Y")
    df[list(NUMERIC)] = df[list(NUMERIC)].astype(float)
    df[list(CATEGORICAL)] = df[list(CATEGORICAL)].astype(str)
    return df[[*FEATURES, DATE, TARGET]]


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop rows outside the contract and report how many each column cost."""
    dropped = {}
    keep = pd.Series(True, index=df.index)
    for name, f in NUMERIC.items():
        ok = df[name].between(f.min, f.max) | (df[name].isna() & f.nullable)
        dropped[name] = int((~ok).sum())
        keep &= ok
    for name, f in CATEGORICAL.items():
        ok = df[name].isin(f.values)
        dropped[name] = int((~ok).sum())
        keep &= ok
    return df[keep].reset_index(drop=True), dropped


def split(df: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    s = cfg["split"]
    start, holdout, live = (
        pd.Timestamp(s[k]) for k in ("train_start", "holdout_start", "live_start")
    )
    d = df[DATE]
    parts = {
        "train": df[(d >= start) & (d < holdout)],
        "holdout": df[(d >= holdout) & (d < live)],
        "live": df[d >= live],
    }
    return {k: v.sort_values(DATE, kind="stable").reset_index(drop=True) for k, v in parts.items()}


def prepare(cfg: dict, max_drop_rate: float = 0.01) -> dict:
    path, manifest = fetch_raw(cfg)
    raw = load_raw(path)
    df, dropped = clean(raw)
    rate = 1 - len(df) / len(raw)
    if rate > max_drop_rate:
        raise ValueError(f"{rate:.1%} of rows break the feature contract: {dropped}")
    TRAINING_SCHEMA.validate(df)

    out = Path(cfg["data"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "dataset": manifest["name"],
        "dataset_version": manifest["version"],
        "raw_md5": manifest["md5"],
        "raw_rows": len(raw),
        "rows_dropped": dropped,
        "split": cfg["split"],
        "splits": {},
    }
    for name, part in split(df, cfg).items():
        part.to_parquet(out / f"{name}.parquet", index=False)
        meta["splits"][name] = {
            "rows": len(part),
            "default_rate": round(float(part[TARGET].mean()), 4) if len(part) else None,
            "first_month": str(part[DATE].min())[:7],
            "last_month": str(part[DATE].max())[:7],
        }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    log.info("Prepared data: %s", json.dumps(meta["splits"]))
    return meta


def load_split(cfg: dict, name: str) -> pd.DataFrame:
    return pd.read_parquet(Path(cfg["data"]["processed_dir"]) / f"{name}.parquet")


def load_metadata(cfg: dict) -> dict:
    return json.loads((Path(cfg["data"]["processed_dir"]) / "metadata.json").read_text())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    prepare(load_config(ap.parse_args().config))
