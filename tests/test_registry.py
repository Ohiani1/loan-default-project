"""One real training run on synthetic data, then the registry's whole life cycle."""

import json

import mlflow
import numpy as np
import pytest

from training import registry
from training.data import load_split, prepare
from training.schema import FEATURES
from training.train import train


@pytest.fixture(scope="module")
def report(cfg):
    prepare(cfg)
    return train(cfg)


def register_again(cfg, like_version: str) -> str:
    card = registry.model_card(cfg, like_version)
    mv = registry.client(cfg).get_model_version(cfg["mlflow"]["registered_model"], like_version)
    result = {"model_uri": mv.source, "name": card["model_type"], "threshold": card["threshold"]}
    return registry.register(
        cfg,
        result,
        card["holdout_metrics"],
        {k: card[k] for k in ("data_md5", "train_months", "holdout_months")},
    )


def test_training_compares_models_and_beats_the_baseline(cfg, report):
    scores = {k: v["cv_pr_auc"] for k, v in report["comparison"].items()}
    assert len(scores) == 5
    assert report["winner"] != "baseline_prior"
    assert scores[report["winner"]] > scores["baseline_prior"] + 0.1
    assert report["promotion"]["promoted"] and registry.champion_version(cfg) == "1"


def test_every_candidate_logs_params_metrics_and_model(cfg, report):
    registry.client(cfg)
    runs = mlflow.search_runs(experiment_names=[cfg["mlflow"]["experiment"]], output_format="list")
    children = [r for r in runs if "candidate" in r.data.tags]
    assert len(children) == 5
    for r in children:
        assert r.data.params["seed"] == "42" and "cv_pr_auc" in r.data.metrics
        assert r.data.tags["data_md5"] and r.outputs.model_outputs


def test_equal_model_is_not_promoted(cfg, report):
    v2 = register_again(cfg, "1")
    decision = registry.promote(cfg, v2)
    assert not decision["promoted"] and registry.champion_version(cfg) == "1"


def test_promote_then_rollback_then_export(cfg, report, tmp_path, monkeypatch):
    v = register_again(cfg, "1")
    monkeypatch.setitem(cfg["promotion"], "min_delta", -1)  # force a promotion
    assert registry.promote(cfg, v)["promoted"]
    assert registry.champion_version(cfg) == v
    assert registry.rollback(cfg)["champion"] == "1"
    assert registry.champion_version(cfg) == "1"
    with pytest.raises(SystemExit):
        registry.rollback(cfg)

    card = registry.export(cfg, tmp_path / "champion")
    assert card == json.loads((tmp_path / "champion" / "model_card.json").read_text())
    x = load_split(cfg, "holdout")[FEATURES].head(50)
    loaded = mlflow.sklearn.load_model(str(tmp_path / "champion" / "model"))
    np.testing.assert_allclose(
        loaded.predict_proba(x), registry.load_version(cfg, "1").predict_proba(x)
    )


def test_export_leaves_other_folders_alone(cfg, report, tmp_path):
    (tmp_path / "keep.txt").write_text("mine")
    with pytest.raises(SystemExit):
        registry.export(cfg, tmp_path)
    assert (tmp_path / "keep.txt").exists()
