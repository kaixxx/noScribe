import asyncio
import io
import threading
import time
import wave

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from noScribe.inference import TranscriptionSegment
from noScribe.server.api import create_app
from noScribe.server.config import OpenAITranscriptionConfig, ServerConfig
from noScribe.server.jobs import JobScheduler, JobState, JobTask
from noScribe.server.openai_audio import InvalidTranscriptionAudio, decode_transcription_audio
from noScribe.server.openai_transcription import _render


_URL = "/v1/audio/transcriptions"


def _wav():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(bytes(3200))
    return buffer.getvalue()


class Processor:
    def __init__(self):
        self.jobs = []

    def validate_tasks(self, tasks):
        if tasks[0].model not in {"local-whisper/precise", "local-whisper/custom"}:
            raise ValueError("Unknown model")

    def process(self, job, audio_path, emit, is_cancelled):
        self.jobs.append(job)
        assert audio_path.read_bytes() == _wav()
        emit({"type": "segment", "segment": {"start": 0, "end": 1, "text": "Partial"}})
        emit({"type": "task_started", "operation": "transcription", "retry": True})
        emit({"type": "segment", "segment": {"start": 0, "end": 1, "text": " Hello"}})
        emit({"type": "segment", "segment": {"start": 1, "end": 2, "text": " world."}})


def _app(tmp_path, *, processor=None, scheduler=None, **options):
    processor = processor or Processor()
    config = ServerConfig(
        runtime_dir=tmp_path, openai_transcription=OpenAITranscriptionConfig(**options)
    )
    return create_app(config, processor, scheduler=scheduler), processor


def _post(client, **fields):
    return client.post(_URL, data=fields, files={"file": ("sample.wav", _wav(), "audio/wav")})


@pytest.mark.parametrize("response_format, separator", [("srt", ","), ("vtt", ".")])
def test_short_cue_keeps_one_millisecond_after_rounding(response_format, separator):
    segments = [
        TranscriptionSegment(start=0.0015, end=0.002, text="short"),
        TranscriptionSegment(start=59.999, end=59.999, text="boundary"),
    ]
    body = _render(segments, response_format).body.decode()
    assert f"00:00:00{separator}002 --> 00:00:00{separator}003" in body
    assert f"00:00:59{separator}999 --> 00:01:00{separator}000" in body


def test_default_request_transcribes_without_metadata_and_replaces_cpu_retry_segments(tmp_path):
    app, processor = _app(tmp_path)
    response = _post(TestClient(app))
    assert response.status_code == 200
    assert response.json() == {"text": "Hello world."}
    assert response.headers["cache-control"] == "no-store"
    [job] = processor.jobs
    assert job.tasks == (JobTask(
        "transcription", "local-whisper/precise", {"language": None, "include_disfluencies": False}
    ),)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("response_format", "content_type", "first_cue"),
    [
        ("text", "text/plain", "Hello world."),
        ("srt", "text/plain", "1\n00:00:00,000 --> 00:00:01,000\nHello"),
        ("vtt", "text/vtt", "WEBVTT\n\n1\n00:00:00.000 --> 00:00:01.000\nHello"),
    ],
)
def test_formats_and_language_override(tmp_path, response_format, content_type, first_cue):
    app, processor = _app(tmp_path, model="local-whisper/custom", language="de",
                          include_disfluencies=True, response_format="vtt")
    response = _post(TestClient(app), model="whisper-1", language="en", response_format=response_format)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(content_type)
    assert response.text.startswith(first_cue)
    assert processor.jobs[0].tasks == (JobTask(
        "transcription", "local-whisper/custom", {"language": "en", "include_disfluencies": True}
    ),)


@pytest.mark.parametrize(
    ("fields", "status", "code", "param"),
    [
        ({"model": "unavailable"}, 404, "model_not_found", "model"),
        ({"language": "eng"}, 400, "invalid_request", "language"),
        ({"response_format": "diarized_json"}, 400, "invalid_request", "response_format"),
        ({"stream": "true"}, 400, "invalid_request", "stream"),
        ({"temperature": "0.5"}, 400, "invalid_request", "temperature"),
    ],
)
def test_invalid_options_return_openai_errors_and_remove_the_upload(tmp_path, fields, status, code, param):
    app, processor = _app(tmp_path)
    response = _post(TestClient(app), **fields)
    assert response.status_code == status
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["code"] == code
    assert response.json()["error"]["param"] == param
    assert not processor.jobs
    assert not list(tmp_path.iterdir())


def test_file_limit_and_malformed_multipart(tmp_path):
    app, processor = _app(tmp_path, max_upload_bytes=100)
    client = TestClient(app)
    response = _post(client)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "file_too_large"
    response = client.post(_URL, content=b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\nabc',
                           headers={"Content-Type": "multipart/form-data; boundary=x"})
    assert response.status_code == 400
    assert not processor.jobs
    assert not list(tmp_path.iterdir())


def test_multipart_can_be_split_across_chunks_with_file_before_fields(tmp_path):
    app, processor = _app(tmp_path, response_format="text")
    form = (
        b'--x\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n\r\n'
        + _wav()
        + b'\r\n--x\r\nContent-Disposition: form-data; name="language"\r\n\r\nde\r\n--x--\r\n'
    )
    response = TestClient(app).post(
        _URL, content=(form[i:i + 17] for i in range(0, len(form), 17)),
        headers={"Content-Type": "multipart/form-data; boundary=x"},
    )
    assert response.status_code == 200
    assert response.text == "Hello world."
    assert processor.jobs[0].tasks[0].options["language"] == "de"


def test_openai_request_queues_behind_a_native_job(tmp_path):
    scheduler = JobScheduler()
    native = scheduler.submit((JobTask("transcription", "local-whisper/precise"),),
                              audio_filename="native.flac", audio_size=1)
    app, processor = _app(tmp_path, scheduler=scheduler, max_pending_requests=1)
    responses = []
    with TestClient(app) as client:
        caller = threading.Thread(target=lambda: responses.append(_post(client)), daemon=True)
        caller.start()
        try:
            deadline = time.monotonic() + 5
            while not scheduler.queued_count and time.monotonic() < deadline:
                time.sleep(0.01)
            assert scheduler.queued_count == 1
            assert scheduler.active_job_id == native.job_id
            assert not processor.jobs
            rejected = client.post(_URL, content=b"not a multipart body")
            assert rejected.status_code == 429
            assert len(list(tmp_path.iterdir())) == 1
        finally:
            scheduler.cancel(native.job_id, native.token)
            caller.join(5)
    assert responses[0].json() == {"text": "Hello world."}
    assert not list(tmp_path.iterdir())


def test_full_shared_queue_returns_429_and_removes_staged_audio(tmp_path):
    scheduler = JobScheduler(max_queued=0)
    scheduler.submit((JobTask("transcription", "local-whisper/precise"),),
                     audio_filename="native.flac", audio_size=1)
    app, processor = _app(tmp_path, scheduler=scheduler)
    response = _post(TestClient(app))
    assert response.status_code == 429
    assert response.headers["retry-after"] == "5"
    assert response.json()["error"]["type"] == "rate_limit_error"
    assert not processor.jobs
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("queued", [False, True])
def test_disconnect_releases_job_and_upload(tmp_path, queued):
    started = threading.Event()
    cancelled = threading.Event()

    class BlockingProcessor(Processor):
        def process(self, job, audio_path, emit, is_cancelled):
            started.set()
            assert cancelled.wait(5)
            assert is_cancelled()

        def cancel(self):
            cancelled.set()

    scheduler = JobScheduler()
    native = scheduler.submit((JobTask("transcription", "local-whisper/precise"),),
                              audio_filename="native.flac", audio_size=1) if queued else None
    app, _ = _app(tmp_path, processor=BlockingProcessor(), scheduler=scheduler)
    form = (
        b'--x\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n\r\n'
        + _wav() + b'\r\n--x--\r\n'
    )

    async def simulate_disconnect():
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1", "method": "POST", "scheme": "http", "path": _URL,
            "headers": [(b"content-type", b"multipart/form-data; boundary=x")],
            "query_string": b"", "server": ("localhost", 80), "client": ("localhost", 1234),
        }
        received_body = False

        async def receive():
            nonlocal received_body
            if not received_body:
                received_body = True
                return {"type": "http.request", "body": form}
            deadline = time.monotonic() + 5
            while not (scheduler.queued_count if queued else started.is_set()):
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            return {"type": "http.disconnect"}

        async def send(_message):
            pass

        await asyncio.wait_for(app(scope, receive, send), timeout=10)

    asyncio.run(simulate_disconnect())
    assert not list(tmp_path.iterdir())
    assert scheduler.queued_count == 0
    if native is None:
        assert cancelled.is_set()
        assert scheduler.active_job_id is None
    else:
        assert not started.is_set()
        assert scheduler.get(native.job_id, native.token).state is JobState.READY_FOR_UPLOAD


@pytest.mark.parametrize(
    ("container", "codec", "sample_rate"),
    [
        ("wav", "pcm_s16le", 16000),
        ("mp3", "libmp3lame", 44100),
        ("ipod", "aac", 44100),
        ("flac", "flac", 16000),
        ("ogg", "libopus", 48000),
    ],
)
def test_decodes_supported_audio_and_bounds_decoded_duration(tmp_path, container, codec, sample_rate):
    path = tmp_path / "input.openai"
    target = tmp_path / "converted.wav"
    with av.open(str(path), mode="w", format=container) as output:
        stream = output.add_stream(codec, rate=sample_rate, layout="mono")
        frame = av.AudioFrame.from_ndarray(
            np.zeros((1, sample_rate // 10), dtype=np.int16), format="s16", layout="mono",
        )
        frame.sample_rate = sample_rate
        for packet in stream.encode(frame) + stream.encode(None):
            output.mux(packet)
    decode_transcription_audio(path, target, 1, lambda: False)
    with wave.open(str(target), "rb") as audio:
        assert audio.getnchannels() == 1
        assert audio.getframerate() == 16000
        assert audio.getnframes() > 0
    with pytest.raises(InvalidTranscriptionAudio, match="duration limit"):
        decode_transcription_audio(path, target, 0.01, lambda: False)


def test_real_server_processor_decodes_audio_and_reports_invalid_audio(tmp_path):
    from noScribe.inference import TranscriptionInfo, TranscriptionSegment
    from noScribe.models import ModelDescriptor, ModelRef
    from noScribe.server.processor import RegistryWorkflowProcessor

    class Registry:
        def list_models(self):
            return [ModelDescriptor(
                ref=ModelRef("local-whisper", "precise"), display_name="precise",
                engine="whisper", capabilities=frozenset({"transcription"}),
            )]

        def transcribe(self, request, on_segment, **_callbacks):
            with wave.open(request.audio_path, "rb") as audio:
                assert audio.getnchannels() == 1
                assert audio.getframerate() == 16000
                assert audio.getnframes() == 1600
            on_segment(TranscriptionSegment(0, 0.1, "Decoded."))
            return TranscriptionInfo(duration=0.1, language="en")

    app, _ = _app(tmp_path, processor=RegistryWorkflowProcessor(Registry()))
    client = TestClient(app)
    assert _post(client).json() == {"text": "Decoded."}
    response = client.post(_URL, files={"file": ("wrong.wav", b"invalid", "audio/wav")})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_audio"
    assert not list(tmp_path.iterdir())


def test_official_openai_sdk(tmp_path):
    openai = pytest.importorskip("openai")
    app, _ = _app(tmp_path)
    with TestClient(app) as http_client, openai.OpenAI(
        api_key="local-test-key", base_url="http://testserver/v1",
        http_client=http_client, max_retries=0,
    ) as client:
        result = client.audio.transcriptions.create(model="whisper-1", file=("sample.wav", _wav()))
    assert result.text == "Hello world."
