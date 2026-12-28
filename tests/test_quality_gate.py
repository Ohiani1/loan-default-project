import copy
import json
import shutil

import pytest

from training import registry
from training.data import prepare
from training.quality_gate import as_markdown, run_gate
from training.train import train


@pytest.fixture(scope="module")
def champion(cfg, tmp_path_factory):
    prepare(cfg)
    train(cfg)
    out = tmp_path_factory.mktemp("gate") / "champion"
    registry.export(cfg, out)
    return out


@pytest.fixture
def gate_cfg(cfg):
    """Synthetic data has its own score level, so only the relative checks are strict."""
    cfg = copy.deepcopy(cfg)
    cfg["quality_gate"] |= {"min_pr_auc_lift": 1.1, "max_cost_vs_no_model": 1.0}
    return cfg


def failures(checks) -> list[str]:
    return [c["check"] for c in checks if not c["passed"]]


def edit_card(folder, out, **changes):
    shutil.copytree(folder, out)
    card = json.loads((out / "model_card.json").read_text())
    (out / "model_card.json").write_text(json.dumps(card | changes))
    return out


def test_unchanged_model_passes(gate_cfg, champion):
    checks = run_gate(gate_cfg, champion, champion)
    assert failures(checks) == [] and len(checks) == 6
    assert "❌" not in as_markdown(checks)


def test_worse_training_code_fails(gate_cfg, champion):
    kind = json.loads((champion / "model_card.json").read_text())["model_type"]
    gate_cfg["models"][kind] = {"type": "dummy", "params": {"strategy": "prior"}}
    assert failures(run_gate(gate_cfg, champion)) == ["pr_auc after retraining with this code"]


def test_champion_worse_than_main_fails(gate_cfg, champion):
    gate_cfg["quality_gate"]["max_drop"] = -0.01  # demand a gain that an equal model can't show
    assert "Champion pr_auc, against main" in failures(run_gate(gate_cfg, champion, champion))


def test_limits_fail_a_weak_model(gate_cfg, champion):
    gate_cfg["quality_gate"] |= {"min_pr_auc_lift": 99, "max_cost_vs_no_model": 0.01}
    assert len(failures(run_gate(gate_cfg, champion))) == 2


def test_card_that_does_not_match_the_model_or_data_fails(gate_cfg, champion, tmp_path):
    card = json.loads((champion / "model_card.json").read_text())
    metrics = card["holdout_metrics"] | {"pr_auc": 0.99}
    wrong = edit_card(champion, tmp_path / "c", holdout_metrics=metrics, data_md5="0" * 32)
    assert len(failures(run_gate(gate_cfg, wrong))) == 2
