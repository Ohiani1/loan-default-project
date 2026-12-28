"""Append-only JSON Lines logs, one file per UTC day.

  predictions-YYYY-MM-DD.jsonl  one line per scored loan
  rejections-YYYY-MM-DD.jsonl   one line per request that failed validation

Rejections are kept because nulls, renamed fields and out-of-range values never
reach the prediction log: data-quality monitoring has to look for them here.

On AWS, serving/log_shipper.py copies these files to S3, and read_log reads both.
"""

import json
import os
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime
from pathlib import Path

import boto3
import pandas as pd


class PredictionLog:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def write(self, kind: str, records: list[dict]) -> None:
        now = datetime.now(UTC)
        stamp = now.isoformat(timespec="milliseconds")
        lines = "".join(json.dumps({"timestamp": stamp, **r}) + "\n" for r in records)
        # One append per call, so lines from other threads and workers don't mix.
        fd = os.open(
            self.folder / f"{kind}-{now.date()}.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND
        )
        with open(fd, "wb", buffering=0) as f:
            data = lines.encode()
            if f.write(data) != len(data):
                raise OSError("The log line was only partly written; is the disk full?")


def _s3_logs(bucket: str, kind: str) -> Iterator[tuple[date, Callable[[], str]]]:
    s3 = boto3.client("s3")
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=f"{kind}/dt="):
        for item in page.get("Contents", []):
            key = item["Key"]
            day = date.fromisoformat(key.split("/")[1].removeprefix("dt="))
            yield day, lambda key=key: s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode()


def _local_logs(folder: Path, kind: str) -> Iterator[tuple[date, Callable[[], str]]]:
    for path in sorted(folder.glob(f"{kind}-*.jsonl")):
        yield date.fromisoformat(path.stem.removeprefix(f"{kind}-")), path.read_text


def read_log(source: str | Path, kind: str = "predictions", since: date | None = None):
    """Return a log as a DataFrame. Inputs become `input.<feature>` columns.

    `source` is a local folder, or "s3://bucket" for the logs of every AWS container.
    """
    if str(source).startswith("s3://"):
        logs = _s3_logs(str(source).removeprefix("s3://").strip("/"), kind)
    else:
        logs = _local_logs(Path(source), kind)
    rows = []
    for day, read in logs:
        if since is None or day >= since:
            rows += [json.loads(line) for line in read().splitlines()]
    return pd.json_normalize(rows)
