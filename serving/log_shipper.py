"""Copy the local prediction logs to S3, because a cloud container's disk dies with it.

Every INTERVAL seconds, and once more at shutdown, the lines added since the last
upload become a new object:

  s3://BUCKET/predictions/dt=YYYY-MM-DD/<container>-<byte offset>.jsonl

Requests never wait for S3. If an upload fails, the lines stay on disk and are
sent with the next one. A container that is killed outright loses at most one interval.
"""

import logging
import threading
import uuid
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from serving import metrics

log = logging.getLogger("uvicorn.error")
INTERVAL = 60.0


class LogShipper:
    def __init__(self, folder: str | Path, bucket: str, interval: float = INTERVAL):
        self.folder, self.bucket, self.interval = Path(folder), bucket, interval
        self.container = uuid.uuid4().hex[:12]
        self.sent: dict[Path, int] = {}
        # Short timeouts, so the last upload fits in the time ECS allows for shutdown.
        self.s3 = boto3.client(
            "s3",
            config=Config(connect_timeout=3, read_timeout=5, retries={"total_max_attempts": 2}),
        )
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="log-shipper", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.ship()
        self.ship()

    def ship(self) -> None:
        for path in sorted(self.folder.glob("*.jsonl")):
            try:
                self._ship_file(path)
            except (BotoCoreError, ClientError, OSError):
                metrics.UPLOAD_FAILURES.inc()
                log.exception("Could not upload %s; will retry", path.name)

    def _ship_file(self, path: Path) -> None:
        kind, day = path.stem.split("-", 1)
        start = self.sent.get(path, 0)
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read()
        data = data[: data.rfind(b"\n") + 1]  # leave a half-written line for next time
        if data:
            # The offset makes the name repeatable: a retry overwrites, never duplicates.
            key = f"{kind}/dt={day}/{self.container}-{start:012d}.jsonl"
            self.s3.put_object(Bucket=self.bucket, Key=key, Body=data)
            self.sent[path] = start + len(data)
        elif date.fromisoformat(day) < datetime.now(UTC).date() - timedelta(days=1):
            path.unlink()  # sent in full, and nothing writes to it any more
            self.sent.pop(path, None)
