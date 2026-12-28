"""Send real loans through the API, change them on purpose, and see whether the alert fires.

Run: python -m monitoring.drill SCENARIO [--expect ok|alert] [--url URL --logs LOGS]

  none             loans from early 2016, unchanged: the alert must stay quiet
  income_drop      every income is 40% lower, as in a recession
  monthly_income   40% of requests send monthly income as annual; every value is still valid
  bad_fields       15% of requests have a null, a renamed field or an impossible value

It starts its own copy of the API, unless --url names one that is running. Never point it
at the live API: made-up loans would end up in the real prediction log.
"""

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from monitoring.report import write_report
from serving.smoke_test import call, wait_until_up
from training.config import ROOT, load_config
from training.data import load_split
from training.schema import DATE, FEATURES

BATCH = 20


def income_drop(loans, rng):
    return loans.assign(revenue=loans["revenue"] * 0.6)


def monthly_income(loans, rng):
    # Whole requests, as if one of several partners had changed its export.
    wrong = np.repeat(rng.random(len(loans) // BATCH + 1) < 0.4, BATCH)[: len(loans)]
    return loans.assign(revenue=loans["revenue"].where(~wrong, loans["revenue"] / 12))


SHIFTS = {"income_drop": income_drop, "monthly_income": monthly_income}
SCENARIOS = ("none", *SHIFTS, "bad_fields")


def break_loan(loan: dict, kind: int) -> dict:
    if kind == 0:
        return {**loan, "dti_n": None}
    if kind == 1:
        return {("fico" if k == "fico_n" else k): v for k, v in loan.items()}
    return {**loan, "fico_n": 9999}


def make_requests(loans, scenario: str, seed: int = 42) -> list[list[dict]]:
    rng = np.random.default_rng(seed)
    if scenario in SHIFTS:
        loans = SHIFTS[scenario](loans, rng)
    rows = loans[FEATURES].to_dict("records")
    batches = [rows[i : i + BATCH] for i in range(0, len(rows), BATCH)]
    if scenario == "bad_fields":
        for batch in batches:
            if rng.random() < 0.15:
                batch[0] = break_loan(batch[0], int(rng.integers(3)))
    return batches


def replay(url: str, batches: list[list[dict]]) -> dict[int, int]:
    """Send every batch, and count the answers by status."""
    seen: dict[int, int] = {}
    for loans in batches:
        status, _ = call(f"{url}/predict/batch", {"loans": loans}, os.environ.get("API_KEY"))
        seen[status] = seen.get(status, 0) + 1
    if unexpected := set(seen) - {200, 422}:
        raise SystemExit(f"The API answered {unexpected}, so the drill proves nothing.")
    return seen


@contextmanager
def own_api(logs: Path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if k != "PREDICTION_LOG_BUCKET"}
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "serving.app:app", "--port", str(port)]
        + ["--log-level", "warning"],
        cwd=ROOT,
        env={**env, "PREDICTION_LOG_DIR": str(logs.resolve())},
    )
    try:
        wait_until_up(f"http://127.0.0.1:{port}", 60, None)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.terminate()
        server.wait(timeout=30)


def early_2016(rows: int):
    """The first months after the holdout, before the file's skew towards short loans grows."""
    live = load_split(load_config(), "live")
    live = live[live[DATE] < "2016-04"]
    return live.sample(min(rows, len(live)), random_state=42)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("scenario", choices=SCENARIOS)
    ap.add_argument("--rows", type=int, default=5000)
    ap.add_argument("--out", type=Path, default=Path("reports"))
    ap.add_argument("--expect", choices=("ok", "alert"), help="fail unless this is the result")
    ap.add_argument("--url", help="use this running API; needs --logs")
    ap.add_argument("--logs", type=Path, help="that API's log folder")
    args = ap.parse_args()
    if bool(args.url) != bool(args.logs):
        ap.error("--url and --logs go together")

    requests = make_requests(early_2016(args.rows), args.scenario)
    start = time.perf_counter()
    if args.url:
        logs, answers = args.logs, replay(args.url.rstrip("/"), requests)
    else:
        logs = args.out / "logs"
        shutil.rmtree(logs, ignore_errors=True)  # an earlier drill's traffic
        logs.mkdir(parents=True)
        with own_api(logs) as url:
            answers = replay(url, requests)
    print(f"Sent {len(requests)} requests in {time.perf_counter() - start:.0f}s: {answers}\n")

    report = write_report(logs, args.out)
    print((args.out / "report.md").read_text())
    if args.expect and report["status"] != args.expect:
        raise SystemExit(f"FAILED: expected {args.expect}, got {report['status']}")
