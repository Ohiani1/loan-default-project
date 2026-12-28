import json

import pandas as pd
import pytest

from training import registry
from training.config import ROOT
from training.data import prepare
from training.retrain import retrain
from training.train import train


@pytest.fixture(scope="module")
def committed(cfg, tmp_path_factory):
    """A champion exported from another machine's registry, as the one in git is."""
    prepare(cfg)
    train(cfg)
    folder = tmp_path_factory.mktemp("export") / "champion"
    registry.export(cfg, folder)
    card = json.loads((folder / "model_card.json").read_text())
    (folder / "model_card.json").write_text(json.dumps({**card, "version": "7"}))
    return folder


def fresh_registry(cfg, folder) -> dict:
    ml = {"tracking_uri": f"sqlite:///{folder / 'new.db'}", "artifact_root": str(folder / "new")}
    return {**cfg, "mlflow": {**cfg["mlflow"], **ml}}


def files(folder) -> dict:
    return {p.name: p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_same_data_keeps_the_champion(cfg, committed, tmp_path):
    before = files(committed)
    decision = retrain(fresh_registry(cfg, tmp_path), committed)
    assert not decision["promoted"]
    assert decision["challenger"] == decision["champion"]
    assert files(committed) == before


def test_a_better_model_replaces_it_and_gets_the_next_version(cfg, committed, tmp_path):
    new = fresh_registry(cfg, tmp_path)
    new["promotion"] = {"min_delta": -1}  # stands in for data that makes a better model
    decision = retrain(new, committed)
    card = json.loads((committed / "model_card.json").read_text())
    assert decision["promoted"] and decision["new_version"] == card["version"] == "8"
    assert (committed / "reference.parquet").exists()


def test_reference_matches_the_committed_champion():
    folder = ROOT / "models" / "champion"
    card = json.loads((folder / "model_card.json").read_text())
    reference = pd.read_parquet(folder / "reference.parquet")
    assert list(reference) == card["features"] and len(reference) == 20_000


def test_reference_from_other_data_is_refused(cfg, tmp_path):
    prepare(cfg)
    card = {"version": "3", "data_md5": "something else", "train_months": "2011-01..2014-12"}
    with pytest.raises(SystemExit, match="other data"):
        registry.write_reference(cfg, tmp_path, card)
