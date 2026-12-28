"""Draw the drift report as an interactive Evidently page: reports/drift.html.

Run: uv run --no-project --with-requirements monitoring/requirements-evidently.txt \\
       python -m monitoring.evidently_page reports

It uses our PSI and limits, so the page and the alert can't disagree about a feature.
"""

import argparse
import os
import warnings
from pathlib import Path

os.environ["DO_NOT_TRACK"] = "1"  # Evidently sends usage statistics otherwise
warnings.filterwarnings("ignore", category=SyntaxWarning)

import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from evidently import DataDefinition, Dataset, Report  # noqa: E402
from evidently.legacy.calculations.stattests import StatTest, register_stattest  # noqa: E402
from evidently.legacy.core import ColumnType  # noqa: E402
from evidently.presets import DataDriftPreset  # noqa: E402

from monitoring.drift import psi  # noqa: E402

HERE = Path(__file__).parent


def decile_psi(reference_data, current_data, feature_type, threshold):
    value = psi(reference_data, current_data)
    return value, value >= threshold


def make_page(folder: Path) -> Path:
    limits = yaml.safe_load((HERE / "config.yaml").read_text())["drift"]
    reference = pd.read_parquet(HERE.parent / "models" / "champion" / "reference.parquet")
    current = pd.read_parquet(folder / "current.parquet")
    if len(current) < limits["min_rows"]:
        raise SystemExit("Not enough loans for a drift page")
    register_stattest(
        StatTest(
            name="decile_psi",
            display_name="PSI over training deciles",
            allowed_feature_types=[ColumnType.Categorical, ColumnType.Numerical],
            default_threshold=limits["alert"],
        ),
        decile_psi,
    )
    numeric = list(reference.select_dtypes("number"))
    columns = DataDefinition(
        numerical_columns=numeric, categorical_columns=[c for c in reference if c not in numeric]
    )
    # One drifted feature raises our alert. Evidently's headline would wait for half of them.
    preset = DataDriftPreset(
        method="decile_psi", threshold=limits["alert"], drift_share=1 / len(reference.columns)
    )
    report = Report([preset])
    result = report.run(
        Dataset.from_pandas(current, columns), Dataset.from_pandas(reference, columns)
    )
    out = folder / "drift.html"
    result.save_html(str(out))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    print(make_page(ap.parse_args().folder))
