"""Check a running API from outside. Uses only the standard library.

Run: API_KEY=... python serving/smoke_test.py URL [--wait SECONDS]
"""

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

CARD = Path(__file__).resolve().parent.parent / "models" / "champion" / "model_card.json"
STEADY = 10
LOAN = {
    "revenue": 62000,
    "dti_n": 16.8,
    "loan_amnt": 12000,
    "fico_n": 692,
    "emp_length": "5 years",
    "purpose": "debt_consolidation",
    "home_ownership_n": "RENT",
    "addr_state": "CA",
}


def call(url: str, body: dict | None = None, key: str | None = None) -> tuple[int, dict]:
    headers = {"content-type": "application/json"} | ({"x-api-key": key} if key else {})
    data = json.dumps(body).encode() if body is not None else None
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, data, headers), timeout=15
        ) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as e:
        return e.code, {}


def check(name: str, got, wanted) -> None:
    if got != wanted:
        raise SystemExit(f"FAILED {name}: got {got}, wanted {wanted}")
    print(f"ok     {name}")


def wait_until_up(base: str, seconds: float, run_id: str | None) -> None:
    """Wait for STEADY good answers in a row from the expected model.

    One is not enough: the old container may still be draining, and the first deployment
    on AWS answered three requests and then gave a 503.
    """
    deadline, last, good = time.monotonic() + seconds, None, 0
    while True:
        try:
            last = call(f"{base}/model-info")
            if last[0] == 200 and run_id in (None, last[1]["run_id"]):
                good += 1
                if good == STEADY:
                    return
                time.sleep(0.5)
                continue
        except OSError as e:
            last = e
        good = 0
        if time.monotonic() > deadline:
            raise SystemExit(f"FAILED: the expected model did not answer in {seconds:g}s ({last})")
        time.sleep(3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("url")
    ap.add_argument("--wait", type=float, default=60)
    ap.add_argument("--any-model", action="store_true", help="don't compare with this checkout")
    args = ap.parse_args()
    base, key = args.url.rstrip("/"), os.environ.get("API_KEY")

    wait_until_up(
        base, args.wait, None if args.any_model else json.loads(CARD.read_text())["run_id"]
    )
    check("health", call(f"{base}/health")[0], 200)
    status, body = call(f"{base}/predict", LOAN, key)
    check("prediction", status, 200)
    check("probability is valid", 0 < body["default_probability"] < 1, True)
    check("bad input is refused", call(f"{base}/predict", LOAN | {"fico_n": 9000}, key)[0], 422)
    if key:
        check("no key is refused", call(f"{base}/predict", LOAN)[0], 401)
        check("wrong key is refused", call(f"{base}/predict", LOAN, key + "x")[0], 401)
