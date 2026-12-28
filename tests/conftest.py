"""Synthetic loans with the real file's columns, so tests need no download."""

import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from training.config import load_config
from training.data import file_md5
from training.schema import CATEGORICAL

N = 6000


def make_raw(n: int = N, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = pd.date_range("2011-01-01", "2018-12-01", freq="MS")
    fico = rng.integers(660, 850, n)
    dti = rng.uniform(0, 40, n)
    logit = -1.5 - (fico - 720) / 30 + (dti - 18) / 12
    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "issue_d": rng.choice(months.strftime("%b-%Y"), n),
            "revenue": rng.lognormal(11, 0.5, n).round(),
            "dti_n": dti.round(2),
            "loan_amnt": rng.integers(40, 1600, n) * 25.0,
            "fico_n": fico.astype(float),
            "experience_c": rng.integers(0, 2, n),
        }
    )
    for name, f in CATEGORICAL.items():
        df[name] = rng.choice(f.values, n)
    df["zip_code"] = "940xx"
    df["title"] = "loan"
    df["desc"] = ""
    df["Default"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


@pytest.fixture
def raw() -> pd.DataFrame:
    return make_raw()


@pytest.fixture(scope="module")
def cfg(tmp_path_factory) -> dict:
    """A config with its own data and registry for each test file, and small models."""
    root = tmp_path_factory.mktemp("platform")
    cfg = copy.deepcopy(load_config())
    (root / "raw").mkdir()
    make_raw().to_csv(root / "raw" / "loans.csv", index=False)
    manifest = {
        "name": "synthetic",
        "version": "test",
        "url": "unused",
        "filename": "loans.csv",
        "md5": file_md5(root / "raw" / "loans.csv"),
    }
    (root / "manifest.yaml").write_text(yaml.safe_dump(manifest))
    cfg["data"] = {
        "manifest": str(root / "manifest.yaml"),
        "raw_dir": str(root / "raw"),
        "processed_dir": str(root / "processed"),
    }
    cfg["mlflow"] |= {
        "tracking_uri": f"sqlite:///{root / 'mlflow.db'}",
        "artifact_root": str(root / "artifacts"),
    }
    for m in cfg["models"].values():
        if "n_estimators" in m["params"]:
            m["params"]["n_estimators"] = 20
        for k in ("min_samples_leaf", "min_child_samples"):
            if k in m["params"]:
                m["params"][k] = 20
    return cfg
