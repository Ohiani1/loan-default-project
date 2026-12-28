from datetime import UTC, date, datetime, timedelta

import boto3
import pytest
from botocore.exceptions import ClientError
from moto import mock_aws

from serving.log_shipper import LogShipper
from serving.prediction_log import PredictionLog, read_log

BUCKET = "prediction-logs"


@pytest.fixture
def s3(monkeypatch):
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(name, "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with mock_aws():
        client = boto3.client("s3")
        client.create_bucket(Bucket=BUCKET)
        yield client


def ids(kind="predictions", **kw) -> list[int]:
    df = read_log(f"s3://{BUCKET}", kind, **kw)
    return [] if df.empty else df["n"].tolist()


def test_each_line_is_uploaded_once(s3, tmp_path):
    log, shipper = PredictionLog(tmp_path), LogShipper(tmp_path, BUCKET)
    log.write("predictions", [{"n": 1}, {"n": 2}])
    log.write("rejections", [{"n": 9}])
    shipper.ship()
    shipper.ship()  # nothing new
    log.write("predictions", [{"n": 3}])
    shipper.ship()
    assert ids() == [1, 2, 3] and ids("rejections") == [9]
    assert ids(since=date.max) == []


def test_two_containers_do_not_overwrite_each_other(s3, tmp_path):
    for n in (1, 2):
        PredictionLog(tmp_path / str(n)).write("predictions", [{"n": n}])
        LogShipper(tmp_path / str(n), BUCKET).ship()
    assert sorted(ids()) == [1, 2]


def test_failed_upload_is_retried(s3, tmp_path, monkeypatch):
    log, shipper = PredictionLog(tmp_path), LogShipper(tmp_path, BUCKET)
    log.write("predictions", [{"n": 1}])

    def down(**kwargs):
        raise ClientError({"Error": {"Code": "503"}}, "PutObject")

    with monkeypatch.context() as m:
        m.setattr(shipper.s3, "put_object", down)
        shipper.ship()
    assert ids() == []
    shipper.ship()
    assert ids() == [1]


def test_half_written_line_waits(s3, tmp_path):
    path, shipper = tmp_path / f"predictions-{datetime.now(UTC).date()}.jsonl", None
    path.write_text('{"n": 1}\n{"n": ')
    shipper = LogShipper(tmp_path, BUCKET)
    shipper.ship()
    assert ids() == [1]
    with open(path, "a") as f:
        f.write("2}\n")
    shipper.ship()
    assert ids() == [1, 2]


def test_old_files_are_deleted_only_after_upload(s3, tmp_path):
    old = tmp_path / f"predictions-{datetime.now(UTC).date() - timedelta(days=2)}.jsonl"
    old.write_text('{"n": 1}\n')
    shipper = LogShipper(tmp_path, BUCKET)
    shipper.ship()
    assert old.exists()
    shipper.ship()
    assert not old.exists() and ids() == [1]


def test_stop_uploads_what_is_left(s3, tmp_path):
    shipper = LogShipper(tmp_path, BUCKET, interval=3600)
    shipper.start()
    PredictionLog(tmp_path).write("predictions", [{"n": 1}])
    shipper.stop()
    assert ids() == [1]
