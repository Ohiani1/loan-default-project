"""The feature contract. Training, the API and monitoring should all import it."""

from dataclasses import dataclass

import pandera.pandas as pa

TARGET = "Default"
DATE = "issue_d"


@dataclass(frozen=True)
class Numeric:
    description: str
    min: float
    max: float
    nullable: bool = False


@dataclass(frozen=True)
class Categorical:
    description: str
    values: tuple[str, ...]
    nullable: bool = False


STATES = tuple(
    "AK AL AR AZ CA CO CT DC DE FL GA HI IA ID IL IN KS KY LA MA MD ME MI MN MO MS MT NC ND "
    "NE NH NJ NM NV NY OH OK OR PA RI SC SD TN TX UT VA VT WA WI WV WY".split()
)

NUMERIC: dict[str, Numeric] = {
    "revenue": Numeric("Borrower's self-reported annual income, USD", 0, 20_000_000),
    "dti_n": Numeric("Monthly debt payments excluding mortgage / monthly income, percent", 0, 1000),
    "loan_amnt": Numeric("Loan amount requested, USD", 500, 40_000),
    "fico_n": Numeric("FICO score at application, midpoint of the reported range", 300, 850),
}

CATEGORICAL: dict[str, Categorical] = {
    "emp_length": Categorical(
        "Employment length",
        ("< 1 year", "1 year", *(f"{n} years" for n in range(2, 10)), "10+ years", "NI"),
    ),
    "purpose": Categorical(
        "Loan purpose",
        (
            "car",
            "credit_card",
            "debt_consolidation",
            "educational",
            "home_improvement",
            "house",
            "major_purchase",
            "medical",
            "moving",
            "other",
            "renewable_energy",
            "small_business",
            "vacation",
            "wedding",
        ),
    ),
    "home_ownership_n": Categorical("Home ownership", ("MORTGAGE", "OWN", "RENT", "OTHER")),
    "addr_state": Categorical("US state of the borrower", STATES),
}

FEATURES = [*NUMERIC, *CATEGORICAL]

# In the file but not used, with the reason. Kept here so the choice is visible.
EXCLUDED = {
    "id": "identifier",
    "experience_c": "the same value (1) for all but 25 of 1,347,681 loans",
    "zip_code": "can stand in for race and income of an area (fair-lending risk)",
    "title": "free text, and mostly repeats purpose",
    "desc": "free text, and empty for most loans",
}


def feature_columns() -> dict[str, pa.Column]:
    cols = {}
    for name, f in NUMERIC.items():
        cols[name] = pa.Column(float, pa.Check.in_range(f.min, f.max), nullable=f.nullable)
    for name, f in CATEGORICAL.items():
        cols[name] = pa.Column(str, pa.Check.isin(f.values), nullable=f.nullable)
    return cols


FEATURE_SCHEMA = pa.DataFrameSchema(feature_columns(), strict=True)
TRAINING_SCHEMA = pa.DataFrameSchema(
    {
        **feature_columns(),
        DATE: pa.Column("datetime64[ns]", coerce=True),
        TARGET: pa.Column(int, pa.Check.isin([0, 1])),
    },
    strict=True,
)
