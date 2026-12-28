import copy

import pandas as pd
import pandera.errors
import pytest

from training.data import clean, fetch_raw, load_split, prepare, split
from training.evaluate import time_folds
from training.schema import DATE, EXCLUDED, FEATURE_SCHEMA, FEATURES


@pytest.fixture
def frame(raw):
    raw[DATE] = pd.to_datetime(raw[DATE], format="%b-%Y")
    return raw


def test_splits_do_not_overlap_in_time(frame, cfg):
    parts = split(frame, cfg)
    assert parts["train"][DATE].max() < parts["holdout"][DATE].min()
    assert parts["holdout"][DATE].max() < parts["live"][DATE].min()
    assert sum(map(len, parts.values())) == len(frame)


def test_each_fold_validates_on_later_loans(frame, cfg):
    train = split(frame, cfg)["train"]
    folds = list(time_folds(train[DATE], cfg["split"]["cv_folds"]))
    assert len(folds) == 4
    for tr, va in folds:
        assert train[DATE].iloc[tr].max() < train[DATE].iloc[va].min()


def test_clean_drops_and_counts_out_of_range_rows(frame):
    frame.loc[0, "fico_n"] = 9999
    frame.loc[1, "purpose"] = "bribery"
    out, dropped = clean(frame)
    assert len(out) == len(frame) - 2
    assert dropped["fico_n"] == 1 and dropped["purpose"] == 1


def test_changed_file_is_refused(cfg, tmp_path):
    bad = copy.deepcopy(cfg)
    text = open(cfg["data"]["manifest"]).read()
    (tmp_path / "m.yaml").write_text(text.replace("md5: ", "md5: 0"))
    bad["data"]["manifest"] = str(tmp_path / "m.yaml")
    with pytest.raises(ValueError, match="md5"):
        fetch_raw(bad)


def test_prepare_refuses_data_that_mostly_breaks_the_contract(cfg, raw, tmp_path):
    from training.data import file_md5

    raw["fico_n"] = 0
    raw.to_csv(tmp_path / "loans.csv", index=False)
    (tmp_path / "m.yaml").write_text(
        f"name: x\nversion: x\nurl: x\nfilename: loans.csv\nmd5: {file_md5(tmp_path / 'loans.csv')}"
    )
    bad = copy.deepcopy(cfg)
    bad["data"] = {
        "manifest": str(tmp_path / "m.yaml"),
        "raw_dir": str(tmp_path),
        "processed_dir": str(tmp_path / "out"),
    }
    with pytest.raises(ValueError, match="contract"):
        prepare(bad)


def test_feature_schema_rejects_bad_input(cfg):
    prepare(cfg)
    good = load_split(cfg, "holdout")[FEATURES].head(20)
    FEATURE_SCHEMA.validate(good)
    with pytest.raises(pandera.errors.SchemaError):
        FEATURE_SCHEMA.validate(good.assign(dti_n=-5.0))
    with pytest.raises(pandera.errors.SchemaError):
        FEATURE_SCHEMA.validate(good.drop(columns="revenue"))


def test_identifiers_and_target_are_not_features():
    assert not {*EXCLUDED, "Default", DATE} & set(FEATURES)
