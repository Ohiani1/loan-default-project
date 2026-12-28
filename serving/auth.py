"""API key check for the endpoints that score loans.

API_KEY unset: open, for local use. Set: callers must send it as X-API-Key.
On AWS the key comes from SSM Parameter Store, and a task whose key can't be read doesn't start.
"""

import logging
import os
import secrets

from fastapi import HTTPException, Request, Security
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

log = logging.getLogger("uvicorn.error")
MESSAGE = "Send a valid API key in the X-API-Key header."
# auto_error=False: with no key configured, a missing header is fine.
_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def load_key() -> str | None:
    key = os.environ.get("API_KEY")
    if key is None:
        log.warning("API_KEY is not set, so anyone who can reach this API can use it")
    elif not key.strip():
        # A blank key is a broken deployment, not a request for an open API.
        raise ValueError("API_KEY is set but empty")
    return key


def allowed(request: Request) -> bool:
    expected = request.app.state.api_key
    given = request.headers.get("x-api-key", "")
    return expected is None or secrets.compare_digest(given.encode(), expected.encode())


def require_key(request: Request, _: str | None = Security(_header)) -> None:
    if not allowed(request):
        raise HTTPException(401, MESSAGE)


def refusal() -> JSONResponse:
    return JSONResponse({"detail": MESSAGE}, status_code=401)
