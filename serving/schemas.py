"""Request and response models.

LoanApplication is built from training/schema.py, so the API can't drift from
the contract the model was trained on.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from training.schema import CATEGORICAL, NUMERIC

MAX_BATCH = 1000

EXAMPLE = {
    "revenue": 62000,
    "dti_n": 16.8,
    "loan_amnt": 12000,
    "fico_n": 692,
    "emp_length": "5 years",
    "purpose": "debt_consolidation",
    "home_ownership_n": "RENT",
    "addr_state": "CA",
}


def _fields() -> dict:
    fields = {}
    for name, f in NUMERIC.items():
        kind = float | None if f.nullable else float
        # strict: "62000" and true are mistakes in the caller's code, not numbers.
        fields[name] = (
            kind,
            Field(ge=f.min, le=f.max, strict=True, allow_inf_nan=False, description=f.description),
        )
    for name, f in CATEGORICAL.items():
        kind = Literal[f.values]
        fields[name] = (kind | None if f.nullable else kind, Field(description=f.description))
    return fields


# extra="forbid" turns a misspelled or renamed field into an error.
LoanApplication = create_model(
    "LoanApplication",
    __config__=ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE}),
    **_fields(),
)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    loans: list[LoanApplication] = Field(min_length=1, max_length=MAX_BATCH)


class _Response(BaseModel):
    model_config = ConfigDict(protected_namespaces=())  # allows names like model_version


class Prediction(_Response):
    prediction_id: str
    default_probability: float
    decision: Literal["approve", "decline"]
    threshold: float = Field(description="Declined when the probability is at or above this")
    model_version: str


class BatchResponse(_Response):
    predictions: list[Prediction] = Field(description="In the order the loans were sent")


class Health(_Response):
    status: Literal["ok"]
    model_version: str


class ModelInfo(_Response):
    name: str
    version: str
    model_type: str
    trained_at: datetime
    threshold: float
    features: list[str]
    train_months: str
    holdout_months: str
    holdout_metrics: dict[str, float]
    data_md5: str
    run_id: str


class FieldError(BaseModel):
    field: str = Field(examples=["loans.3.fico_n"])
    problem: str


class ValidationFailure(BaseModel):
    message: str
    errors: list[FieldError]
