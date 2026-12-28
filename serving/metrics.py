"""Prometheus metrics, served at /metrics."""

import time

from fastapi import Request
from prometheus_client import Counter, Histogram

LATENCY = Histogram(
    "http_request_duration_seconds",
    "Time to answer a request; its count, split by status, gives request and error rates",
    ["path", "status"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
PREDICTIONS = Counter("predictions_total", "Loans scored", ["decision", "model_version"])
LOG_FAILURES = Counter("log_write_failures_total", "Log writes that failed", ["kind"])
UPLOAD_FAILURES = Counter("log_upload_failures_total", "Log uploads to S3 that failed")


async def measure(request: Request, call_next):
    start, status = time.perf_counter(), "500"
    try:
        response = await call_next(request)
        status = str(response.status_code)
        return response
    finally:
        # The route, not the raw URL: unknown URLs would each add a new series.
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        LATENCY.labels(path, status).observe(time.perf_counter() - start)
