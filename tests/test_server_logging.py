import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from noScribe.server import audit
from noScribe.server.api import create_app
from noScribe.server.config import ServerConfig, load_server_config
from noScribe.server.jobs import JobTask
from noScribe.worker_errors import WorkerError


@pytest.fixture
def log_config(tmp_path):
    logger = audit.LOGGER
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    logger.handlers = []
    config = ServerConfig(log_file=tmp_path / "logs" / "server.log",
                          runtime_dir=tmp_path / "runtime", log_user_header="X-noScribe-User")
    handler = audit.configure_logging(config)
    try:
        yield config
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.handlers = handlers
        logger.setLevel(level)
        logger.propagate = propagate


def records(config):
    return [json.loads(line) for line in config.log_file.read_text(encoding="utf-8").splitlines()]


def test_log_rotation_is_bounded_and_json_remains_readable(log_config):
    handler = audit.LOGGER.handlers[0]
    handler.maxBytes = 1024
    handler.backupCount = 2
    for index in range(80):
        audit.write("processing_started", job_id=f"job-{index}", user_id="researcher")
    files = list(log_config.log_file.parent.iterdir())
    assert len(files) == 3
    assert all(path.stat().st_size <= 1024 for path in files)
    entries = [json.loads(line) for path in files
               for line in path.read_text(encoding="utf-8").splitlines()]
    assert entries[-1]["time"].endswith("+00:00")
    assert any(entry["job_id"] == "job-79" for entry in entries)
    assert len(entries) < 80


class DiagnosticProcessor:
    def validate_tasks(self, tasks):
        pass

    def process(self, job, audio_path, emit, is_cancelled):
        emit({"type": "task_started", "operation": "transcription", "task_index": 0})
        emit({"type": "log", "msg": "Worker state: stage=transcription device=cuda"})
        emit({"type": "log", "msg": "CrispASR: decoding audio 0.00–180.00 s"})
        emit({"type": "log", "msg": "Available RAM: 8094 MiB, weights: 1447 MiB"})
        emit({"type": "log", "msg": "cuda: 11250 MiB free"})
        emit({"type": "log", "msg": "private transcript and private-audio.flac"})
        emit({"type": "segment", "segment": {"start": 0, "end": 1,
                                                "text": "private transcript"}})
        raise WorkerError({
            "error": "private transcript in private-audio.flac secret-api-key",
            "trace": 'File "C:/private/location/decoder.py", line 42, in decode\n'
                     '  print("private transcript")\nValueError: private-audio.flac',
            "exception_type": "builtins.ValueError", "stage": "transcription", "device": "cuda",
        })

    def cancel(self):
        pass


def test_native_job_logs_lifecycle_and_diagnostics_without_sensitive_content(log_config):
    client = TestClient(create_app(log_config, DiagnosticProcessor()))
    response = client.post("/noscribe/jobs", headers={
        "X-noScribe-User": "researcher-7", "Authorization": "Bearer secret-api-key",
    }, json={
        "tasks": [{"type": "transcription", "model": "local-crispasr/precise",
                   "options": {"language": "de", "include_disfluencies": True}}],
        "audio": {"filename": "private-audio.flac", "size": 4},
    })
    assert response.status_code == 202
    job = response.json()
    response = client.post(f"/noscribe/jobs/{job['job_id']}/audio", content=b"fLaC",
                           headers={"Content-Type": "audio/flac",
                                    "X-noScribe-Job-Token": job["job_token"]})
    assert response.status_code == 200
    entries = records(log_config)
    by_event = {entry["event"]: entry for entry in entries}
    assert {"job_reserved", "upload_ready", "upload_started", "upload_completed",
            "processing_started", "task_started", "worker_state", "audio_window",
            "worker_memory", "worker_gpu_memory", "processing_failed", "cleanup_completed",
            "processing_finished", "job_finished"} <= by_event.keys()
    assert all(entry["user_id"] == "researcher-7" and entry["job_id"] == job["job_id"]
               for entry in entries)
    assert by_event["job_reserved"]["file_type"] == ".flac"
    assert by_event["job_reserved"]["tasks"][0]["options"]["language"] == "de"
    assert by_event["processing_failed"]["worker_frames"] == [
        {"file": "decoder.py", "line": 42, "function": "decode"}]
    assert by_event["processing_failed"]["level"] == "ERROR"
    assert by_event["processing_finished"]["elapsed_seconds"] >= 0
    text = log_config.log_file.read_text(encoding="utf-8")
    for private in ("private transcript", "private-audio", "secret-api-key",
                    "private/location", job["job_token"]):
        assert private not in text


def test_openai_job_captures_authenticated_user_and_only_file_suffix(log_config):
    class Processor(DiagnosticProcessor):
        def process(self, job, audio_path, emit, is_cancelled):
            emit({"type": "segment", "segment": {"start": 0, "end": 1,
                                                    "text": "confidential words"}})

    client = TestClient(create_app(log_config, Processor()))
    response = client.post("/v1/audio/transcriptions", headers={"X-noScribe-User": "account-3"},
                           files={"file": ("secret-interview.mp3", b"audio", "audio/mpeg")})
    assert response.status_code == 200
    entries = records(log_config)
    reservation = next(item for item in entries if item["event"] == "job_reserved")
    assert reservation["file_type"] == ".mp3"
    assert all(entry["user_id"] == "account-3" for entry in entries)
    assert "secret-interview" not in json.dumps(entries)
    assert "confidential words" not in json.dumps(entries)


@pytest.mark.parametrize("header,value,expected", [
    (None, "researcher", "unknown"),
    ("X-noScribe-User", "researcher", "researcher"),
    ("X-noScribe-User", "injected\ntranscript", "unknown"),
    ("X-noScribe-User", "", "unknown"),
    ("X-noScribe-User", "a" * 129, "unknown"),
])
def test_identity_requires_configured_header_and_valid_value(header, value, expected):
    request = Request({"type": "http", "headers": [(b"x-noscribe-user", value.encode())]})
    assert audit.identity(request, ServerConfig(log_user_header=header)) == expected


@pytest.mark.parametrize("options", [
    {"log_max_bytes": 100}, {"log_backup_count": 0}, {"log_backup_count": 101},
    {"log_user_header": "Authorization"}, {"log_user_header": "X-Api-Key"},
    {"log_user_header": "Cookie"}, {"log_user_header": "X-noScribe-Job-Token"},
    {"log_user_header": "injected\nheader"},
])
def test_invalid_logging_configuration_is_rejected(options):
    with pytest.raises(ValueError):
        ServerConfig(**options)


def test_default_log_path_is_relative_to_config_file(tmp_path):
    path = tmp_path / "config.yml"
    path.write_text("{}", encoding="utf-8")
    config = load_server_config(path)
    assert config.log_file == tmp_path / "logs" / "noscribe-server.log"
    assert config.log_max_bytes * (config.log_backup_count + 1) == 50 * 1024 * 1024


def test_custom_model_names_and_arbitrary_options_are_not_logged():
    result = audit.task_details([JobTask("transcription", "private-model-name", {
        "language": "private words", "prompt": "confidential transcript", "include_disfluencies": True,
    })])
    assert result == [{"operation": "transcription", "model": "custom",
                       "options": {"include_disfluencies": True}}]


def test_traceback_excludes_exception_message_source_lines_and_absolute_path():
    try:
        raise ValueError("sensitive interview content")
    except ValueError as error:
        details = audit.failure(error)
    assert details["exception_type"] == "ValueError"
    assert details["frames"][-1]["file"] == "test_server_logging.py"
    assert "sensitive interview content" not in json.dumps(details)
    assert audit.code_file("C:\\private\\interview.wav") == "native"


def test_exception_chain_preserves_error_codes_without_messages_or_filenames():
    try:
        try:
            raise OSError(28, "disk full with private details", "sensitive.wav")
        except OSError as cause:
            raise RuntimeError("could not process sensitive.wav") from cause
    except RuntimeError as error:
        details = audit.failure(error)
    assert details["cause"]["exception_type"] == "OSError"
    assert details["cause"]["errno"] == 28
    assert "sensitive" not in json.dumps(details)
    assert "private details" not in json.dumps(details)


def test_request_rejection_does_not_log_untrusted_url(log_config):
    client = TestClient(create_app(log_config, DiagnosticProcessor()))
    assert client.get("/private-audio.flac?key=secret-api-key").status_code == 404
    [entry] = records(log_config)
    assert entry["event"] == "request_rejected"
    assert entry["route"] == "other"
    assert "private-audio" not in json.dumps(entry)
    assert "secret-api-key" not in json.dumps(entry)


@pytest.mark.parametrize("startup_failure", [False, True])
def test_module_entry_point_initializes_and_closes_persistent_log(log_config, monkeypatch,
                                                               startup_failure):
    from noScribe.server import __main__ as entry

    path = log_config.log_file.parent / "server.yml"
    path.write_text(json.dumps({"log_file": str(log_config.log_file)}), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["noscribe-server", "--config", str(path)])
    monkeypatch.setattr(entry.os, "umask", lambda mask: None)
    class Registry:
        def get(self, plugin_id):
            raise ValueError("Plugin not installed")

    monkeypatch.setattr(entry, "create_server_registry", lambda config: Registry())
    processor = DiagnosticProcessor()
    closed = []
    monkeypatch.setattr(processor, "close", lambda: closed.append(True), raising=False)
    monkeypatch.setattr(entry, "RegistryWorkflowProcessor", lambda *a, **kw: processor)
    monkeypatch.setattr(entry, "create_app", lambda *args: object())

    def run(app, **options):
        assert options["access_log"] is False
        if startup_failure:
            raise RuntimeError("private startup details")

    monkeypatch.setattr(entry.uvicorn, "run", run)
    if startup_failure:
        with pytest.raises(RuntimeError):
            entry.main()
    else:
        entry.main()
    entries = records(log_config)
    assert entries[0]["event"] == "server_starting"
    assert entries[0]["versions"]["python"]
    assert entries[-1]["event"] == "server_stopped"
    assert closed == [True]
    assert not audit.LOGGER.handlers
    assert "private startup details" not in json.dumps(entries)


def test_worker_configuration_omits_paths_and_arbitrary_settings():
    settings = SimpleNamespace(device="cpu", cpu_threads=8, vad_threshold=0.5,
                               model_path="sensitive-filename", token="secret-token")
    registry = SimpleNamespace(get=lambda plugin_id: SimpleNamespace(settings=settings))
    result = audit.configured_workers(registry)
    assert result["local-crispasr"] == {"device": "cpu", "cpu_threads": 8, "vad_threshold": 0.5}
    assert "sensitive" not in json.dumps(result)
    assert "secret-token" not in json.dumps(result)
