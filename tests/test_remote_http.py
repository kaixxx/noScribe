import json
import io
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from noScribe.http_api_protocol import NOSCRIBE_HTTP_API_PROTOCOL_VERSION, OPUS_UPLOAD_FEATURE
from noScribe.inference import (
    DiarizationRequest,
    InferenceCancelled,
    InferenceWorkflowRequest,
    TranscriptionRequest,
)
from noScribe.inference import InferenceWorkerError
from noScribe.models import ModelRef
from noScribe.plugins.factory import register_remote_profiles
from noScribe.plugins.registry import BackendRegistry
from noScribe.plugins.remote_http import RemoteHttpPlugin
from noScribe.plugins.remote_http.plugin import _CancelableUpload, _iter_lines
from noScribe.plugins.remote_profiles import RemoteBackendProfile


def _profile(url, **overrides):
    values = {
        "id": "ifs-server",
        "name": "IfS-Server",
        "driver": "noscribe-http-v1",
        "url": url,
        "api_key": "test-key",
        "enabled": True,
    }
    values.update(overrides)
    return RemoteBackendProfile(**values)


@contextmanager
def _workflow_server(retry=False, api_version=NOSCRIBE_HTTP_API_PROTOCOL_VERSION,
                     evidence=((0.9,),), failure=None, opus=False, queued=True,
                     stall=None, lease=False):
    received = []
    operations = []
    features = ["queued_workflows"] if queued else []
    if opus:
        features.append(OPUS_UPLOAD_FEATURE)
    if lease:
        features.append("client_lease")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            received.append(("GET", self.path, self.headers, b""))
            if self.path == "/noscribe/models":
                self._json(200, {
                    "protocol_version": api_version,
                    "server_version": "workflow-test",
                    "features": features,
                    "client_lease_interval_seconds": 0.1 if lease else 15,
                    "data": [
                        {
                            "id": "local-crispasr/precise",
                            "name": "precise",
                            "engine": "whisper",
                            "capabilities": ["transcription"],
                        },
                        {
                            "id": "local-pyannote/default",
                            "name": "Pyannote",
                            "engine": "pyannote",
                            "capabilities": ["diarization"],
                        },
                        {"id": "llm", "name": "Local LLM"},
                    ],
                })
            elif self.path == "/noscribe/jobs/job-1":
                self._json(200, {
                    "job_id": "job-1",
                    "state": "ready_for_upload",
                    "position": 0,
                })
            else:
                self.send_error(404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            received.append(("POST", self.path, self.headers, body))
            if self.path == "/noscribe/jobs":
                operations[:] = [task["type"] for task in json.loads(body)["tasks"]]
                self._json(202, {
                    "job_id": "job-1",
                    "job_token": "job-secret",
                    "state": "queued",
                    "position": 1,
                })
                return
            if self.path != "/noscribe/jobs/job-1/audio":
                self.send_error(404)
                return
            events = [
                {"type": "progress", "operation": "diarization", "step": "diarization", "pct": 50},
                {"type": "progress", "operation": "transcription", "pct": 25, "detail": "inference"},
                {
                    "type": "task_result",
                    "task_index": 0,
                    "operation": "diarization",
                    "ok": True,
                    "extensions": {"test-backend": {"evidence": evidence}},
                    "segments": [
                        {"speaker": "SPEAKER_00", "start": 0.0, "end": 1.0}
                    ],
                },
                {
                    "type": "segment",
                    "task_index": 1,
                    "operation": "transcription",
                    "segment": {"start": 0.0, "end": 1.0, "text": "Hello"},
                },
                {
                    "type": "task_result",
                    "task_index": 1,
                    "operation": "transcription",
                    "ok": True,
                    "info": {"duration": 1.0, "language": "en"},
                },
                {"type": "result", "ok": True},
            ]
            if failure is not None:
                events = [{"type": "result", "ok": False, **failure}]
            if retry:
                events[3:3] = [
                    {"type": "segment", "task_index": 1, "operation": "transcription",
                     "segment": {"start": 0, "end": 1, "text": "GPU partial"}},
                    {"type": "task_started", "task_index": 1,
                     "operation": "transcription", "retry": True},
                ]
            events = [
                event for event in events
                if "operation" not in event or event["operation"] in operations
            ]
            for event in events:
                if "operation" in event:
                    event["task_index"] = operations.index(event["operation"])
            payload = b"".join(
                json.dumps(event).encode("utf-8") + b"\n" for event in events
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if stall is not None:
                # Send headers, but leave the stream silent until the test ends.
                stall.wait(10)
            self.wfile.write(payload)

        def do_DELETE(self):
            received.append(("DELETE", self.path, self.headers, b""))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _json(self, status, value):
            payload = json.dumps(value).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, _format, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True  # a handler still writing to a stuck reader must not hold up the teardown
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/noscribe", received
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_remote_http_plugin_loads_models_and_streams_transcription(tmp_path):
    audio_path = tmp_path / "audio.flac"
    audio_path.write_bytes(b"fLaC-test-audio")

    with _workflow_server() as (url, received):
        plugin = RemoteHttpPlugin(_profile(url))
        segments = []
        progress = []
        info = plugin.transcribe(
            TranscriptionRequest(
                str(audio_path),
                ModelRef("ifs-server", "local-crispasr/precise"),
                language="en",
            ),
            on_segment=segments.append,
            on_progress=lambda percent, detail: progress.append((percent, detail)),
        )
        plugin.close()

    assert plugin.manifest.name == "IfS-Server"
    assert [str(model.ref) for model in plugin.list_models()] == [
        "ifs-server:local-crispasr/precise",
        "ifs-server:local-pyannote/default",
    ]
    assert segments[0].text == "Hello"
    assert progress == [(25.0, "inference")]
    assert info.language == "en"
    assert all(
        request[2].get("Authorization") == "Bearer test-key"
        for request in received
    )
    assert [(method, path) for method, path, _, _ in received] == [
        ("GET", "/noscribe/models"),
        ("POST", "/noscribe/jobs"),
        ("GET", "/noscribe/jobs/job-1"),
        ("POST", "/noscribe/jobs/job-1/audio"),
    ]
    assert json.loads(received[1][3]) == {
        "tasks": [{
            "type": "transcription",
            "model": "local-crispasr/precise",
            "options": {"multilingual": False, "include_disfluencies": True, "language": "en"},
        }],
        "audio": {"filename": "audio.flac", "size": audio_path.stat().st_size},
    }
    assert received[2][2]["X-noScribe-Job-Token"] == "job-secret"
    assert received[3][3] == audio_path.read_bytes()


def test_remote_http_plugin_maps_diarization_seconds_to_milliseconds(tmp_path):
    audio_path = tmp_path / "audio.flac"
    audio_path.write_bytes(b"fLaC-test-audio")

    with _workflow_server() as (url, received):
        plugin = RemoteHttpPlugin(_profile(url))
        progress = []
        segments = plugin.diarize(
            DiarizationRequest(
                str(audio_path),
                ModelRef("ifs-server", "local-pyannote/default"),
                num_speakers=2,
            ),
            on_progress=lambda step, percent: progress.append((step, percent)),
        )
        plugin.close()

    assert json.loads(received[1][3])["tasks"] == [{
        "type": "diarization",
        "model": "local-pyannote/default",
        "options": {"num_speakers": 2},
    }]
    assert progress == [("diarization", 50)]
    assert segments[0].start_ms == 0
    assert segments[0].end_ms == 1000
    assert segments[0].label == "SPEAKER_00"


def test_remote_http_plugin_refuses_uncompressed_transport_file(tmp_path):
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"not-uploaded")

    with _workflow_server() as (url, received):
        plugin = RemoteHttpPlugin(_profile(url))
        try:
            plugin.transcribe(
                TranscriptionRequest(
                    str(audio_path),
                    ModelRef("ifs-server", "local-crispasr/precise"),
                ),
                on_segment=lambda _segment: None,
            )
        except InferenceWorkerError as error:
            assert "FLAC" in str(error)
        else:
            raise AssertionError("WAV upload was not rejected")
        finally:
            plugin.close()

    assert not any(item[0] == "POST" for item in received)


def test_cancelable_upload_stops_before_reading_more_audio():
    cancel_event = threading.Event()
    upload = _CancelableUpload(io.BytesIO(b"x" * 200_000), cancel_event)

    assert len(upload.read(200_000)) == 64 * 1024
    cancel_event.set()
    try:
        upload.read(200_000)
    except InferenceCancelled:
        pass
    else:
        raise AssertionError("Canceled upload continued reading audio")


def test_remote_connection_error_has_short_gui_message():
    try:
        RemoteHttpPlugin(_profile("http://127.0.0.1:1/noscribe"))
    except InferenceWorkerError as error:
        assert error.user_message_id == "err_remote_backend_connection"
        assert error.user_message_params == {"name": "IfS-Server"}
        assert "127.0.0.1" in str(error)
    else:
        raise AssertionError("Unavailable backend did not fail")


def test_remote_model_catalog_can_be_refreshed_without_recreating_plugin():
    class Response:
        status_code = 200
        ok = True
        text = ""

        def __init__(self, model_id):
            self._model_id = model_id

        def json(self):
            return {
                "protocol_version": NOSCRIBE_HTTP_API_PROTOCOL_VERSION,
                "server_version": "test",
                "features": ["queued_workflows"],
                "data": [{
                    "id": self._model_id,
                    "name": self._model_id,
                    "engine": "test",
                    "capabilities": ["transcription"],
                }],
            }

    class Session:
        def __init__(self):
            self.model_ids = iter(("old-model", "new-model"))

        def get(self, *_args, **_kwargs):
            return Response(next(self.model_ids))

        def close(self):
            pass

    plugin = RemoteHttpPlugin(
        _profile("https://example.invalid/noscribe"), session=Session()
    )
    assert [model.ref.model_id for model in plugin.list_models()] == ["old-model"]

    plugin.refresh_models()

    assert [model.ref.model_id for model in plugin.list_models()] == ["new-model"]


@pytest.mark.parametrize(
    ("compression", "supports_opus", "suffix", "content_type"),
    [
        (False, True, ".flac", "audio/flac"),
        (True, False, ".flac", "audio/flac"),
        (True, True, ".opus", "audio/ogg"),
    ],
)
def test_remote_http_plugin_queues_combined_workflow_and_uploads_once(
    tmp_path, compression, supports_opus, suffix, content_type
):
    with _workflow_server(opus=supports_opus) as (url, received):
        plugin = RemoteHttpPlugin(_profile(url, compression=compression))
        assert plugin.audio_upload_suffix == suffix
        audio_path = tmp_path / f"audio{suffix}"
        audio_path.write_bytes(b"workflow-audio")
        events = []
        streamed_segments = []
        streamed_diarization = []
        result = plugin.run_workflow(
            InferenceWorkflowRequest(
                str(audio_path),
                transcription=TranscriptionRequest(
                    str(audio_path),
                    ModelRef("ifs-server", "local-crispasr/precise"),
                    language="en",
                    multilingual=0,
                    include_disfluencies=1,
                    extensions={"test-backend": {"custom_option": 2}},
                ),
                diarization=DiarizationRequest(
                    str(audio_path),
                    ModelRef("ifs-server", "local-pyannote/default"),
                ),
            ),
            on_event=events.append,
            on_transcription_segment=streamed_segments.append,
            on_diarization_result=streamed_diarization.extend,
        )
        plugin.close()

    reservations = [
        item for item in received
        if item[0] == "POST" and item[1] == "/noscribe/jobs"
    ]
    uploads = [
        item for item in received
        if item[0] == "POST" and item[1].endswith("/audio")
    ]
    assert len(reservations) == 1
    assert len(uploads) == 1
    reservation = json.loads(reservations[0][3])
    assert reservation["audio"]["filename"] == f"audio{suffix}"
    assert [task["type"] for task in reservation["tasks"]] == [
        "diarization", "transcription"
    ]
    assert reservation["tasks"][1]["options"]["multilingual"] is False
    assert reservation["tasks"][1]["options"]["include_disfluencies"] is True
    assert reservation["tasks"][1]["options"]["extensions"] == {"test-backend": {"custom_option": 2}}
    assert uploads[0][3] == audio_path.read_bytes()
    assert uploads[0][2]["Content-Type"] == content_type
    assert uploads[0][2]["X-noScribe-Job-Token"] == "job-secret"
    assert result.transcription_info.language == "en"
    assert result.transcription_segments[0].text == "Hello"
    assert result.diarization_segments[0].label == "SPEAKER_00"
    assert result.diarization.extensions == {"test-backend": {"evidence": [[0.9]]}}
    assert [segment.text for segment in streamed_segments] == ["Hello"]
    assert [segment.label for segment in streamed_diarization] == ["SPEAKER_00"]
    assert any(event.get("message_id") == "server_queue_wait" for event in events)
    message_ids = [event.get("message_id") for event in events]
    assert message_ids.index("server_queue_wait") < message_ids.index("streaming_audio")


@pytest.mark.parametrize("diagnostics", [None, {"stage": "preprocessing", "device": "cuda"}])
def test_remote_workflow_failure_is_reported_as_a_job_error(tmp_path, diagnostics):
    audio_path = tmp_path / "audio.flac"
    audio_path.write_bytes(b"fLaC-workflow-audio")
    request = InferenceWorkflowRequest(
        str(audio_path),
        diarization=DiarizationRequest(
            str(audio_path), ModelRef("ifs-server", "local-pyannote/default")
        ),
    )
    failure = {"error": "server_job_failed"}
    if diagnostics is not None:
        failure["diagnostics"] = diagnostics
    with _workflow_server(failure=failure) as (url, _):
        plugin = RemoteHttpPlugin(_profile(url))
        try:
            with pytest.raises(InferenceWorkerError) as caught:
                plugin.run_workflow(request)
        finally:
            plugin.close()

    assert caught.value.user_message_id == "err_remote_backend_job"
    assert caught.value.user_message_params == {"name": "IfS-Server"}
    assert str(caught.value) == (
        "server_job_failed (stage=preprocessing, device=cuda)"
        if diagnostics else "server_job_failed"
    )


def test_remote_registration_skips_disabled_and_isolates_unknown_drivers():
    registry = BackendRegistry()
    profiles = (
        _profile("https://disabled.example.org", id="disabled", enabled=False),
        _profile(
            "https://unknown.example.org",
            id="unknown",
            driver="future-driver",
        ),
    )

    errors = register_remote_profiles(registry, profiles)

    assert registry.list_plugins() == ()
    assert len(errors) == 1
    assert errors[0].profile.id == "unknown"
    assert "Unsupported" in errors[0].message


def test_remote_transcription_replaces_partial_output_on_server_retry(tmp_path):
    path = tmp_path / 'audio.flac'
    path.write_bytes(b'fLaC-test')
    with _workflow_server(retry=True) as (url, _received):
        plugin = RemoteHttpPlugin(_profile(url))
        segments = []
        resets = []

        def reset():
            resets.append([segment.text for segment in segments])
            segments.clear()

        try:
            plugin.transcribe(TranscriptionRequest(str(path), ModelRef('ifs-server', 'local-crispasr/precise')),
                              on_segment=segments.append, on_reset=reset)
        finally:
            plugin.close()
    assert resets == [['GPU partial']]
    assert [segment.text for segment in segments] == ['Hello']


def test_remote_retry_does_not_duplicate_segments_for_consumers_without_reset(tmp_path):
    path = tmp_path / 'audio.flac'
    path.write_bytes(b'fLaC-test')
    with _workflow_server(retry=True) as (url, _received):
        plugin = RemoteHttpPlugin(_profile(url))
        segments = []
        try:
            plugin.transcribe(TranscriptionRequest(str(path), ModelRef('ifs-server', 'local-crispasr/precise')),
                              on_segment=segments.append)
        finally:
            plugin.close()
    assert [segment.text for segment in segments] == ['Hello']


@pytest.mark.parametrize(
    ("server_options", "message"),
    [
        ({"api_version": 1}, "protocol 1"),
        ({"api_version": 2}, "protocol 2"),
        ({"api_version": None}, "protocol None"),
        ({"queued": False}, "queued_workflows"),
    ],
)
def test_remote_rejects_incompatible_servers_during_discovery(server_options, message):
    with _workflow_server(**server_options) as (url, received):
        profile = _profile(url)
        with pytest.raises(InferenceWorkerError, match=message) as caught:
            RemoteHttpPlugin(profile)
        assert caught.value.user_message_id == "err_remote_backend_protocol"

        registry = BackendRegistry()
        errors = register_remote_profiles(registry, (profile,))
        assert not registry.list_plugins()
        assert errors[0].user_message_id == "err_remote_backend_protocol"
    assert {(item[0], item[1]) for item in received} == {("GET", "/noscribe/models")}


def test_remote_cancels_queued_job_with_token_before_upload(tmp_path):
    audio = tmp_path / "audio.flac"
    audio.write_bytes(b"fLaC-test")
    with _workflow_server() as (url, received):
        plugin = RemoteHttpPlugin(_profile(url))
        request = TranscriptionRequest(str(audio), ModelRef("ifs-server", "local-crispasr/precise"))
        try:
            with pytest.raises(InferenceCancelled):
                plugin.transcribe(request, on_segment=lambda _: None, is_cancelled=lambda: True)
        finally:
            plugin.close()

    assert [(method, path) for method, path, _, _ in received] == [
        ("GET", "/noscribe/models"),
        ("POST", "/noscribe/jobs"),
        ("DELETE", "/noscribe/jobs/job-1"),
    ]
    assert received[-1][2]["X-noScribe-Job-Token"] == "job-secret"
    assert received[-1][2]["Authorization"] == "Bearer test-key"


def test_lines_arrive_as_soon_as_they_are_complete():
    """Each line is handed on before more is read, a line split over two reads
    is joined, and CRLF and a last line without a line end are taken too."""
    reads = [b'{"a": 1}\n{"b"', b': 2}\r\n\n{"c": 3}', b""]
    handed = []

    class Raw:
        def read1(self, amount, decode_content=True):
            handed.append("read")
            return reads.pop(0)

    lines = _iter_lines(type("Response", (), {"raw": Raw()})())
    assert next(lines) == b'{"a": 1}' and handed == ["read"]
    assert list(lines) == [b'{"b": 2}', b"", b'{"c": 3}']


def test_a_broken_stream_raises_what_requests_raises():
    """The plugin's handlers catch requests' errors, as iter_lines raised them:
    a connection dropped mid-stream must not escape as urllib3's own."""
    import requests
    from urllib3.exceptions import DecodeError, ProtocolError, ReadTimeoutError, SSLError

    for raised, expected in ((ProtocolError("dropped"), requests.exceptions.ChunkedEncodingError),
                             (ReadTimeoutError(None, "/", "timed out"), requests.exceptions.ConnectionError),
                             (DecodeError("gzip"), requests.exceptions.ContentDecodingError),
                             (SSLError("handshake"), requests.exceptions.SSLError),
                             # what a read raises once cancel() has closed the response
                             (AttributeError("'NoneType' object has no attribute 'read1'"),
                              requests.exceptions.ConnectionError)):
        class Raw:
            closed = True

            def read1(self, amount, decode_content=True):
                raise raised

        with pytest.raises(expected):
            list(_iter_lines(type("Response", (), {"raw": Raw()})()))


def test_a_large_diarization_result_arrives_whole_and_in_time(tmp_path):
    """Speaker probabilities make a diarization result several MB long (Nemotron:
    about 7.7 MB per hour of audio). Read byte by byte, a line of 200 kB took
    27 s and this one did not arrive at all."""
    audio_path = tmp_path / "audio.flac"
    audio_path.write_bytes(b"fLaC-workflow-audio")
    evidence = "A" * 8_000_000
    with _workflow_server(evidence=evidence) as (url, _received):
        plugin = RemoteHttpPlugin(_profile(url))
        results = []
        reader = threading.Thread(target=lambda: results.append(plugin.run_workflow(InferenceWorkflowRequest(
            str(audio_path),
            transcription=TranscriptionRequest(str(audio_path), ModelRef("ifs-server", "local-crispasr/precise")),
            diarization=DiarizationRequest(str(audio_path), ModelRef("ifs-server", "local-pyannote/default")),
        ))), daemon=True)
        reader.start()
        reader.join(timeout=20)  # fails rather than hangs on a reader that is quadratic again
        assert results, "the 8 MB event did not arrive within 20 s"
        plugin.cancel()
        plugin.close()
    assert results[0].diarization.extensions == {"test-backend": {"evidence": evidence}}


@pytest.mark.parametrize("cancel", [True, False])
def test_silent_server_stream_is_interruptible(tmp_path, monkeypatch, cancel):
    import time
    import noScribe.plugins.remote_http.plugin as remote

    monkeypatch.setattr(remote, "_STREAM_IDLE_TIMEOUT", 1.0)
    audio = tmp_path / "audio.flac"
    audio.write_bytes(b"fLaC-test")
    release = threading.Event()
    errors = []
    with _workflow_server(stall=release, lease=True) as (url, received):
        plugin = RemoteHttpPlugin(_profile(url))
        request = TranscriptionRequest(str(audio), ModelRef("ifs-server", "local-crispasr/precise"))

        def run():
            try:
                plugin.transcribe(request, on_segment=lambda _: None)
            except Exception as error:
                errors.append(error)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 3
            while not any(path.endswith("/audio") for _, path, _, _ in received):
                assert time.monotonic() < deadline
                time.sleep(0.02)
            if cancel:
                plugin.cancel()
            thread.join(timeout=3)
            assert not thread.is_alive()
            assert isinstance(errors[0], InferenceCancelled if cancel else InferenceWorkerError)
            assert any(method == "DELETE" for method, *_ in received)
            upload = next(headers for method, path, headers, _ in received
                          if method == "POST" and path.endswith("/audio"))
            assert upload["X-noScribe-Client-Lease"] == "1"
            if not cancel:
                assert sum(method == "GET" and path.endswith("/job-1")
                           for method, path, *_ in received) > 1
        finally:
            release.set()
            plugin.close()
