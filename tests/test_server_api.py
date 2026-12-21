import json
import asyncio
import threading
from pathlib import Path

from fastapi.testclient import TestClient

from noScribe.server import api as server_api
from noScribe.server.api import MAX_RESERVATION_JSON_BYTES, create_app
from noScribe.server.config import ServerConfig
from noScribe.server.jobs import JobScheduler
from noScribe.server.jobs import JobState, JobTask
from noScribe.worker_errors import WorkerError
import pytest


class FakeProcessor:
    def __init__(self):
        self.calls = []
        self.cancelled = False

    def list_models(self):
        return [{
            "id": "precise",
            "name": "precise",
            "engine": "fake",
            "capabilities": ["transcription"],
        }]

    def validate_tasks(self, tasks):
        pass

    def process(self, job, audio_path: Path, emit, is_cancelled):
        self.calls.append((job, audio_path.read_bytes()))
        emit({"type": "status", "message_id": "server.test", "params": {}})

    def cancel(self):
        self.cancelled = True


def _client(tmp_path, **config_values):
    processor = FakeProcessor()
    config = ServerConfig(
        runtime_dir=tmp_path, require_tmpfs=False, **config_values
    )
    scheduler = JobScheduler(max_queued=config.max_queued_jobs)
    return TestClient(create_app(config, processor, scheduler=scheduler)), processor


def _reserve(client, payload=b"fLaC-audio", filename="interview.flac", *, tasks=None):
    if tasks is None:
        tasks = [{"type": "transcription", "model": "precise"}]
    response = client.post("/noscribe/jobs", json={
        "tasks": tasks,
        "audio": {"filename": filename, "size": len(payload)},
    })
    assert response.status_code == 202
    return response.json(), payload


@pytest.mark.parametrize("combined", [False, True])
def test_api_reserves_before_upload_and_streams_without_retaining_audio(tmp_path, combined):
    client, processor = _client(tmp_path)
    tasks = [{"type": "transcription", "model": "precise", "options": {"language": "de"}}]
    if combined:
        tasks.insert(0, {"type": "diarization", "model": "speakers", "options": {}})
    job, payload = _reserve(client, tasks=tasks)

    status_response = client.get(
        f"/noscribe/jobs/{job['job_id']}",
        headers={"X-noScribe-Job-Token": job["job_token"]},
    )
    assert status_response.json()["state"] == "ready_for_upload"
    assert status_response.json()["tasks"] == tasks

    response = client.post(
        f"/noscribe/jobs/{job['job_id']}/audio",
        content=payload,
        headers={
            "Content-Type": "audio/flac",
            "X-noScribe-Job-Token": job["job_token"],
        },
    )

    assert response.status_code == 200
    assert response.headers["Content-Type"] == "application/x-ndjson"
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[-1] == {"type": "result", "ok": True}
    [(processed_job, processed_audio)] = processor.calls
    assert [task.operation for task in processed_job.tasks] == [task["type"] for task in tasks]
    assert processed_audio == payload
    assert list(tmp_path.iterdir()) == []


def test_api_accepts_opus_for_queued_workflows(tmp_path):
    client, processor = _client(tmp_path)
    assert "opus_upload" in client.get("/noscribe/models").json()["features"]
    job, payload = _reserve(client, b"OggS-audio", "interview.opus")
    url = f"/noscribe/jobs/{job['job_id']}/audio"
    headers = {"X-noScribe-Job-Token": job["job_token"]}
    mismatch = client.post(url, content=payload, headers={**headers, "Content-Type": "audio/flac"})
    assert mismatch.status_code == 415
    response = client.post(url, content=payload, headers={**headers, "Content-Type": "audio/ogg"})
    assert response.status_code == 200
    assert json.loads(response.text.splitlines()[-1]) == {"type": "result", "ok": True}

    assert Path(processor.calls[0][0].audio_filename).suffix == ".opus"
    assert processor.calls[0][1] == payload
    assert list(tmp_path.iterdir()) == []


def test_api_reports_failure_metadata_without_worker_messages(tmp_path, monkeypatch, caplog):
    client, processor = _client(tmp_path)

    def fail(*args):
        raise WorkerError({
            "error": "private filename and audio details",
            "trace": "private filesystem traceback",
            "exception_type": "builtins.MemoryError",
            "stage": "preprocessing",
            "device": "cuda",
            "classification": "other",
        })

    monkeypatch.setattr(processor, "process", fail)
    job, payload = _reserve(client)
    response = client.post(
        f"/noscribe/jobs/{job['job_id']}/audio",
        content=payload,
        headers={
            "Content-Type": "audio/flac",
            "X-noScribe-Job-Token": job["job_token"],
        },
    )
    assert response.status_code == 200
    assert json.loads(response.text) == {
        "type": "result", "ok": False, "error": "server_job_failed",
        "diagnostics": {
            "exception_type": "builtins.MemoryError",
            "stage": "preprocessing",
            "device": "cuda",
            "classification": "other",
        },
    }
    assert "private filesystem traceback" not in caplog.text
    assert "private filename and audio details" not in caplog.text
    record = next(record.audit for record in caplog.records
                  if getattr(record, "audit", {}).get("event") == "processing_failed")
    assert record["exception_type"] == "builtins.MemoryError"
    assert record["device"] == "cuda"


def test_api_does_not_accept_upload_until_job_reaches_front(tmp_path):
    client, _processor = _client(tmp_path)
    first, _ = _reserve(client, b"fLaC-first")
    second, payload = _reserve(client, b"fLaC-second")

    response = client.post(
        f"/noscribe/jobs/{second['job_id']}/audio",
        content=payload,
        headers={
            "Content-Type": "audio/flac",
            "X-noScribe-Job-Token": second["job_token"],
        },
    )

    assert response.status_code == 409
    assert first["state"] == "ready_for_upload"
    assert second["state"] == "queued"


def test_api_enforces_size_before_and_during_upload(tmp_path):
    client, _processor = _client(tmp_path, max_upload_bytes=10)
    too_large = client.post("/noscribe/jobs", json={
        "tasks": [{"type": "transcription", "model": "precise"}],
        "audio": {"filename": "large.flac", "size": 11},
    })
    assert too_large.status_code == 413

    job, _ = _reserve(client, b"12345")
    mismatch = client.post(
        f"/noscribe/jobs/{job['job_id']}/audio",
        content=b"123456",
        headers={
            "Content-Type": "audio/flac",
            "X-noScribe-Job-Token": job["job_token"],
        },
    )
    assert mismatch.status_code == 400
    assert list(tmp_path.iterdir()) == []


def test_api_hides_jobs_without_the_capability_token(tmp_path):
    client, _processor = _client(tmp_path)
    job, _ = _reserve(client)

    response = client.get(
        f"/noscribe/jobs/{job['job_id']}",
        headers={"X-noScribe-Job-Token": "wrong"},
    )

    assert response.status_code == 404


def test_queue_limit_returns_429(tmp_path):
    client, _processor = _client(tmp_path, max_queued_jobs=1)
    _reserve(client, b"one")
    _reserve(client, b"two")

    response = client.post("/noscribe/jobs", json={
        "tasks": [{"type": "transcription", "model": "precise"}],
        "audio": {"filename": "three.flac", "size": 5},
    })
    assert response.status_code == 429


def test_reservation_limits_json_size_and_task_count(tmp_path):
    client, _processor = _client(tmp_path)
    too_many_tasks = client.post("/noscribe/jobs", json={
        "tasks": [
            {"type": "transcription", "model": "precise"},
            {"type": "diarization", "model": "speakers"},
            {"type": "transcription", "model": "precise"},
        ],
        "audio": {"filename": "interview.flac", "size": 5},
    })
    assert too_many_tasks.status_code == 422

    duplicate_tasks = client.post("/noscribe/jobs", json={
        "tasks": [
            {"type": "transcription", "model": "precise"},
            {"type": "transcription", "model": "precise"},
        ],
        "audio": {"filename": "interview.flac", "size": 5},
    })
    assert duplicate_tasks.status_code == 422

    oversized = json.dumps({
        "tasks": [{
            "type": "transcription",
            "model": "precise",
            "options": {"padding": "x" * MAX_RESERVATION_JSON_BYTES},
        }],
        "audio": {"filename": "interview.flac", "size": 5},
    })
    too_large = client.post(
        "/noscribe/jobs",
        content=oversized,
        headers={"Content-Type": "application/json"},
    )
    assert too_large.status_code == 413


def test_tempfile_creation_failure_releases_processing_slot(tmp_path, monkeypatch):
    client, _processor = _client(tmp_path)
    first, first_payload = _reserve(client, b"first")
    second, _ = _reserve(client, b"second")

    def fail_mkstemp(**_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(server_api.tempfile, "mkstemp", fail_mkstemp)
    response = client.post(
        f"/noscribe/jobs/{first['job_id']}/audio",
        content=first_payload,
        headers={
            "Content-Type": "audio/flac",
            "X-noScribe-Job-Token": first["job_token"],
        },
    )
    assert response.status_code == 507

    second_status = client.get(
        f"/noscribe/jobs/{second['job_id']}",
        headers={"X-noScribe-Job-Token": second["job_token"]},
    )
    assert second_status.json()["state"] == "ready_for_upload"


def test_route_registration_and_native_model_discovery(tmp_path):
    client, processor = _client(tmp_path)
    assert {
        (method, route.path)
        for route in client.app.routes
        for method in route.methods
        if route.path.startswith(("/noscribe", "/v1")) or route.path == "/health"
    } == {
        ("GET", "/noscribe/health"),
        ("GET", "/noscribe/models"),
        ("POST", "/noscribe/jobs"),
        ("GET", "/noscribe/jobs/{job_id}"),
        ("POST", "/noscribe/jobs/{job_id}/audio"),
        ("DELETE", "/noscribe/jobs/{job_id}"),
        ("POST", "/v1/audio/transcriptions"),
    }
    assert client.get("/noscribe/health").json() == {"ok": True, "active_job": False}
    models = client.get("/noscribe/models").json()
    assert models["protocol_version"] == 3
    assert set(models["features"]) == {"queued_workflows", "opus_upload", "client_lease"}
    assert models["data"] == processor.list_models()


def test_api_cancels_reserved_job_and_promotes_next_job(tmp_path):
    client, processor = _client(tmp_path)
    first, _ = _reserve(client, b"first")
    second, _ = _reserve(client, b"second")
    first_url = f"/noscribe/jobs/{first['job_id']}"

    assert client.delete(
        first_url, headers={"X-noScribe-Job-Token": second["job_token"]}
    ).status_code == 404
    response = client.delete(
        first_url, headers={"X-noScribe-Job-Token": first["job_token"]}
    )
    assert response.status_code == 200
    assert response.json()["state"] == "cancelled"
    assert client.get(
        f"/noscribe/jobs/{second['job_id']}",
        headers={"X-noScribe-Job-Token": second["job_token"]},
    ).json()["state"] == "ready_for_upload"
    assert processor.calls == []


@pytest.mark.parametrize('timeout', [False, True])
def test_cancellation_keeps_slot_until_processor_exits(tmp_path, timeout):
    started = threading.Event()
    cancelled = threading.Event()
    release = threading.Event()

    class BlockingProcessor(FakeProcessor):
        def process(self, job, audio_path, emit, is_cancelled):
            started.set()
            assert release.wait(5)
            assert is_cancelled()

        def cancel(self):
            cancelled.set()

    scheduler = JobScheduler()
    processor = BlockingProcessor()
    service = server_api.InferenceService(
        ServerConfig(runtime_dir=tmp_path, job_timeout_seconds=0.05 if timeout else 30),
        scheduler, processor,
    )
    first = scheduler.submit([JobTask('transcription', 'precise')], audio_filename='one.flac', audio_size=1)
    second = scheduler.submit([JobTask('transcription', 'precise')], audio_filename='two.flac', audio_size=1)
    path = tmp_path / 'one.flac'
    path.write_bytes(b'x')
    snapshot = scheduler.begin_upload(first.job_id, first.token)
    response = service.stream_processing(snapshot, first.token, path)
    try:
        assert started.wait(3)
        if timeout:
            assert cancelled.wait(3)
        else:
            service.cancel(first.job_id, first.token)
        assert scheduler.get(first.job_id, first.token).state is JobState.CANCELING
        assert scheduler.get(second.job_id, second.token).state is JobState.QUEUED
        assert scheduler.active_job_id == first.job_id
    finally:
        release.set()

    promoted = scheduler.wait_for_change(second.job_id, second.token, JobState.QUEUED, 3)
    assert promoted.state is JobState.READY_FOR_UPLOAD
    assert not path.exists()

    async def collect():
        return [json.loads(line) async for line in response.body_iterator]

    events = asyncio.run(collect())
    assert events[-1]['ok'] is False
    assert events[-1]['error'] == ('job_timeout' if timeout else 'job_cancelled')
    # A late repeat cancel must not touch the processor used by a newer job.
    cancelled.clear()
    service.cancel(first.job_id, first.token)
    assert not cancelled.is_set()


def test_unrenewed_client_lease_releases_job(tmp_path):
    class WaitingProcessor(FakeProcessor):
        def process(self, job, audio_path, emit, is_cancelled):
            while not is_cancelled():
                threading.Event().wait(0.01)

    scheduler = JobScheduler()
    processor = WaitingProcessor()
    service = server_api.InferenceService(
        ServerConfig(runtime_dir=tmp_path, client_idle_timeout_seconds=0.1),
        scheduler, processor,
    )
    job = scheduler.submit([JobTask("transcription", "precise")],
                           audio_filename="one.flac", audio_size=1)
    path = tmp_path / "one.flac"
    path.write_bytes(b"x")
    events = service.processing_events(scheduler.begin_upload(job.job_id, job.token),
                                       job.token, path, client_lease=True)
    assert list(events)[-1]["error"] == "client_timeout"
    assert scheduler.active_job_id is None
    assert not path.exists()


def test_client_status_renews_lease(tmp_path):
    import time
    release = threading.Event()

    class WaitingProcessor(FakeProcessor):
        def process(self, job, audio_path, emit, is_cancelled):
            while not release.wait(0.01) and not is_cancelled():
                pass

    scheduler = JobScheduler()
    service = server_api.InferenceService(
        ServerConfig(runtime_dir=tmp_path, client_idle_timeout_seconds=0.4),
        scheduler, WaitingProcessor(),
    )
    job = scheduler.submit([JobTask("transcription", "precise")],
                           audio_filename="one.flac", audio_size=1)
    path = tmp_path / "one.flac"
    path.write_bytes(b"x")
    events = service.processing_events(scheduler.begin_upload(job.job_id, job.token),
                                       job.token, path, client_lease=True)
    try:
        for _ in range(6):
            time.sleep(0.1)
            assert service.job_status(job.job_id, job.token).state is JobState.RUNNING
    finally:
        release.set()
    assert list(events)[-1]["ok"] is True
