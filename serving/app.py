"""Loan default API.

Run: uvicorn serving.app:app
Settings:
  MODEL_DIR              default models/champion
  PREDICTION_LOG_DIR     default logs
  PREDICTION_LOG_BUCKET  also copy the logs to this S3 bucket
  API_KEY                require this key to score loans
"""

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from serving import auth, metrics
from serving.log_shipper import LogShipper
from serving.model import Champion
from serving.prediction_log import PredictionLog
from serving.schemas import (
    BatchRequest,
    BatchResponse,
    Health,
    LoanApplication,
    ModelInfo,
    Prediction,
    ValidationFailure,
)

log = logging.getLogger("uvicorn.error")
ROOT = Path(__file__).resolve().parent.parent
MAX_ERRORS = 100


def write_log(app: FastAPI, kind: str, records: list[dict]) -> None:
    """A full disk must not stop predictions, so failures are counted, not raised."""
    try:
        app.state.log.write(kind, records)
    except OSError:
        metrics.LOG_FAILURES.labels(kind).inc()
        log.exception("Could not write %d %s to the log", len(records), kind)


def predict(app: FastAPI, endpoint: str, loans: list[dict]) -> list[Prediction]:
    champion: Champion = app.state.champion
    start = time.perf_counter()
    scores = champion.score(loans)
    latency_ms = round((time.perf_counter() - start) * 1000, 3)

    results = [
        Prediction(
            prediction_id=str(uuid.uuid4()),
            default_probability=p,
            decision=champion.decide(p),
            threshold=champion.threshold,
            model_version=champion.version,
        )
        for p in scores
    ]
    write_log(
        app,
        "predictions",
        [
            {
                **r.model_dump(),
                "input": loan,
                "endpoint": endpoint,
                # Time to score the whole request, so it is shared by a batch.
                "latency_ms": latency_ms,
                "batch_size": len(loans),
            }
            for r, loan in zip(results, loans, strict=True)
        ],
    )
    for r in results:
        metrics.PREDICTIONS.labels(r.decision, r.model_version).inc()
    return results


def loggable(value):
    """Keep simple values from a rejected request, and only the type of anything else."""
    if value is None or isinstance(value, bool | int | float):
        return repr(value)[:100]
    return value[:100] if isinstance(value, str) else type(value).__name__


def on_invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Broken JSON gets here before the key check has run.
    if request.url.path.startswith("/predict") and not auth.allowed(request):
        return auth.refusal()
    errors = []
    for e in exc.errors()[:MAX_ERRORS]:
        # loc is ("body", "loans", 3, "fico_n"); for broken JSON it is ("body", position).
        path = [] if e["type"] == "json_invalid" else e["loc"][1:]
        errors.append(
            {
                "field": ".".join(map(str, path)) or "body",
                "problem": e["msg"],
                "type": e["type"],
                "value": loggable(e.get("input")),
            }
        )
    count = len(exc.errors())
    write_log(
        request.app,
        "rejections",
        [{"endpoint": request.url.path, "error_count": count, "errors": errors}],
    )
    shown = f" The first {MAX_ERRORS} are listed." if count > MAX_ERRORS else ""
    return JSONResponse(
        status_code=422,
        content={
            "message": f"The request has {count} problem(s), so nothing was scored.{shown}",
            "errors": [{k: e[k] for k in ("field", "problem")} for e in errors],
        },
    )


def create_app(model_dir: str | Path | None = None, log_dir: str | Path | None = None) -> FastAPI:
    model_dir = model_dir or os.environ.get("MODEL_DIR", ROOT / "models" / "champion")
    log_dir = log_dir or os.environ.get("PREDICTION_LOG_DIR", ROOT / "logs")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # A missing or broken model stops startup, so a bad deploy never takes traffic.
        app.state.api_key = auth.load_key()
        app.state.champion = Champion(model_dir)
        app.state.log = PredictionLog(log_dir)
        log.info("Serving %(name)s version %(version)s", app.state.champion.card)
        bucket = os.environ.get("PREDICTION_LOG_BUCKET")
        shipper = LogShipper(log_dir, bucket) if bucket else None
        if shipper:
            shipper.start()
        yield
        if shipper:
            shipper.stop()

    app = FastAPI(title="Loan default API", version="0.1.0", lifespan=lifespan)
    app.add_exception_handler(RequestValidationError, on_invalid)
    app.middleware("http")(metrics.measure)
    scoring = {
        "responses": {401: {"description": auth.MESSAGE}, 422: {"model": ValidationFailure}},
        "dependencies": [Depends(auth.require_key)],
    }

    # These are plain functions, so FastAPI runs them in threads and scoring
    # doesn't block other requests.
    @app.post("/predict", response_model=Prediction, **scoring)
    def predict_one(loan: LoanApplication):
        return predict(app, "/predict", [loan.model_dump()])[0]

    @app.post("/predict/batch", response_model=BatchResponse, **scoring)
    def predict_batch(batch: BatchRequest):
        loans = [loan.model_dump() for loan in batch.loans]
        return {"predictions": predict(app, "/predict/batch", loans)}

    @app.get("/", include_in_schema=False)
    def home():
        return RedirectResponse("/docs")

    @app.get("/health", response_model=Health)
    def health():
        return {"status": "ok", "model_version": app.state.champion.version}

    @app.get("/model-info", response_model=ModelInfo)
    def model_info():
        return app.state.champion.card

    @app.get("/metrics", include_in_schema=False)
    def prometheus():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
