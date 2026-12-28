import numpy as np
import pytest

from training.data import load_split, prepare
from training.evaluate import best_threshold, threshold_metrics
from training.pipeline import build_pipeline
from training.schema import FEATURES, TARGET


@pytest.fixture(scope="module")
def train_df(cfg):
    prepare(cfg)
    return load_split(cfg, "train")


def test_preprocessing_is_fitted_only_on_the_rows_given(cfg, train_df):
    """Extreme rows left out of fit must not move the fitted statistics."""
    fit = train_df.head(1000)
    pipe = build_pipeline(cfg["models"]["logistic_regression"], 42).fit(fit[FEATURES], fit[TARGET])
    imputer = pipe["preprocess"].named_transformers_["numeric"]["impute"]
    assert imputer.statistics_[0] == pytest.approx(fit["dti_n"].median())
    assert pipe["preprocess"].named_transformers_["log_numeric"]["scale"].mean_[0] == pytest.approx(
        np.log1p(fit["revenue"]).mean()
    )


@pytest.mark.parametrize("name", ["logistic_regression", "random_forest", "lightgbm"])
def test_same_seed_gives_same_predictions(cfg, train_df, name):
    x, y = train_df[FEATURES], train_df[TARGET]
    a, b = (build_pipeline(cfg["models"][name], 42).fit(x, y).predict_proba(x) for _ in range(2))
    # Random forest threads add up trees in any order, which moves the last float digit.
    np.testing.assert_allclose(a, b, rtol=1e-12)


def test_unseen_category_and_missing_number_do_not_crash(cfg, train_df):
    model = build_pipeline(cfg["models"]["lightgbm"], 42).fit(train_df[FEATURES], train_df[TARGET])
    row = train_df[FEATURES].head(1).assign(purpose="spaceship", dti_n=np.nan)
    assert 0 <= model.predict_proba(row)[0, 1] <= 1


def test_threshold_minimises_cost():
    rng = np.random.default_rng(1)
    p = rng.random(500).round(2)  # rounding creates ties
    y = (rng.random(500) < p).astype(int)
    grid = [threshold_metrics(y, p, t, 3, 1)["cost_per_loan"] for t in np.linspace(0, 1.01, 102)]
    best = threshold_metrics(y, p, best_threshold(y, p, 3, 1), 3, 1)["cost_per_loan"]
    assert best == pytest.approx(min(grid))


def test_threshold_approves_everyone_when_that_is_cheapest():
    y, p = np.array([0, 0, 0, 1]), np.array([0.9, 0.8, 0.7, 0.1])
    assert not (p >= best_threshold(y, p, 1, 1)).any()
