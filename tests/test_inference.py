from collections import deque
from queue import Empty

import pytest

import noScribe.inference as inference
from noScribe.plugins.local_nemotron import LocalNemotronPlugin
from noScribe.inference import (
    DiarizationRequest,
    DiarizationResult,
    DiarizationSegment,
    LOCAL_CRISPASR_BACKEND,
    LocalWorkerSettings,
    ModelRef,
    TranscriptionInfo,
    TranscriptionRequest,
    TranscriptionSegment,
)


def _crispasr_backend(whisper_models=None, settings=None):
    from noScribe.plugins.local_crispasr import LocalCrispASRPlugin
    from noScribe.plugins.local_crispasr.settings import CrispASRWorkerSettings
    defaults = settings or LocalWorkerSettings()
    return LocalCrispASRPlugin(inference.LocalInferenceBackend(settings=settings), whisper_models or {},
                              settings=CrispASRWorkerSettings(cpu_threads=defaults.cpu_threads,
                                                            vad_threshold=defaults.vad_threshold))


class _FakeQueue:
    def __init__(self, messages):
        self.messages = deque(messages)
        self.closed = False

    def get(self, timeout):
        if not self.messages:
            raise Empty
        return self.messages.popleft()

    def close(self):
        self.closed = True

    def join_thread(self):
        pass


class _FakeProcess:
    def __init__(self, target, args):
        self.target = target
        self.args = args
        self.exitcode = 0
        self.alive = False
        self.closed = False

    def start(self):
        self.alive = True

    def is_alive(self):
        return self.alive

    def join(self, timeout):
        self.alive = False

    def terminate(self):
        self.alive = False

    def close(self):
        self.closed = True


class _FakeContext:
    def __init__(self, messages):
        self.messages = messages
        self.queue = None
        self.process = None

    def Queue(self):
        self.queue = _FakeQueue(self.messages)
        return self.queue

    def start_worker(self, context, target, args):
        result_queue = self.Queue()
        process = self.Process(target, (args, result_queue))
        process.start()
        return process, result_queue

    def Process(self, target, args):
        self.process = _FakeProcess(target, args)
        return self.process


def test_model_reference_round_trip_and_validation():
    model = ModelRef.parse("local-crispasr:my-model")

    assert model == ModelRef("local-crispasr", "my-model")
    assert str(model) == "local-crispasr:my-model"

    with pytest.raises(ValueError):
        ModelRef.parse("missing-backend")


def test_transcription_request_contains_only_job_options():
    request = TranscriptionRequest(
        audio_path="recording.opus",
        model=ModelRef(LOCAL_CRISPASR_BACKEND, "precise"),
        language="de",
        include_disfluencies=False,
    )

    assert request.audio_path == "recording.opus"
    assert str(request.model) == "local-crispasr:precise"
    assert request.language == "de"
    assert not request.include_disfluencies
    assert not hasattr(request, "device")
    assert not hasattr(request, "locale")


def test_transcription_segment_converts_worker_message_and_remains_adjustable():
    segment = TranscriptionSegment.from_mapping(
        {
            "start": 1.25,
            "end": 2.5,
            "text": " Hello",
            "words": [
                {"word": "Hello", "start": 1.25, "end": 2.0, "prob": 0.9}
            ],
        }
    )

    segment.start = 1.5

    assert segment.start == 1.5
    assert segment.text == " Hello"
    assert segment.words[0].word == "Hello"
    assert segment.words[0].probability == 0.9


def test_transcription_info_converts_optional_worker_metadata():
    info = TranscriptionInfo.from_mapping(
        {
            "duration": 12.3,
            "language": "de",
            "language_probability": 0.98,
            "sample_rate": 16000,
        }
    )

    assert info.duration == 12.3
    assert info.language == "de"
    assert info.language_probability == 0.98
    assert info.sample_rate == 16000


def test_diarization_request_and_segment_use_backend_independent_values():
    request = DiarizationRequest(
        audio_path="recording.opus",
        num_speakers=3,
    )
    segment = DiarizationSegment.from_mapping(
        {"start": 520, "end": 4730, "label": "SPEAKER_00"}
    )

    assert request.audio_path == "recording.opus"
    assert request.num_speakers == 3
    assert str(request.model) == "local-nemotron:default"
    assert segment == DiarizationSegment(520, 4730, "SPEAKER_00")


def test_local_backend_translates_worker_stream(monkeypatch):
    context = _FakeContext(
        [
            {"type": "log", "level": "info", "msg": "loaded"},
            {
                "type": "status",
                "level": "info",
                "message_id": "language_detect",
                "params": {"lang": "en", "prob": "0.99"},
            },
            {"type": "progress", "pct": 25, "detail": "audio"},
            {
                "type": "segment",
                "segment": {"start": 0.5, "end": 1.5, "text": "Hello"},
            },
            {
                "type": "result",
                "ok": True,
                "info": {"duration": 1.5, "language": "en"},
            },
        ]
    )
    monkeypatch.setattr(inference, "start_worker", context.start_worker)
    logs = []
    progress = []
    segments = []
    statuses = []

    backend = _crispasr_backend(
        whisper_models={"model": "models/model"},
        settings=LocalWorkerSettings(cpu_threads=8, vad_threshold=0.42),
    )
    result = backend.transcribe(
        TranscriptionRequest(
            "audio.opus", ModelRef(LOCAL_CRISPASR_BACKEND, "model")
        ),
        on_segment=segments.append,
        on_log=lambda level, message: logs.append((level, message)),
        on_status=lambda message_id, params, level: statuses.append(
            (message_id, params, level)
        ),
        on_progress=lambda percent, detail: progress.append((percent, detail)),
    )

    assert result == TranscriptionInfo(duration=1.5, language="en")
    assert segments == [TranscriptionSegment(0.5, 1.5, "Hello")]
    assert logs == [("info", "loaded")]
    assert statuses == [
        ("language_detect", {"lang": "en", "prob": "0.99"}, "info")
    ]
    assert progress == [(25.0, "audio")]
    worker_args = context.process.args[0]
    assert worker_args["model_path"] == "models/model"
    assert worker_args["cpu_threads"] == 8
    assert worker_args["vad_threshold"] == 0.42
    assert "compute_type" not in worker_args
    assert "beam_size" not in worker_args  # model-specific policy in the child
    assert "locale" not in worker_args
    assert context.process.closed
    assert context.queue.closed


def test_diarization_evidence_survives_worker_and_transcription_request(monkeypatch):
    evidence = {"example-plugin": {"scores": [[0.9, 0.1]], "step": 0.08}}
    context = _FakeContext([{
        "type": "result", "ok": True, "extensions": evidence,
        "segments": [{"start": 0, "end": 80, "label": "SPEAKER_00",
                      "extensions": {"example-plugin": {"score": 0.9}}}],
    }])
    monkeypatch.setattr(inference, "start_worker", context.start_worker)
    backend = _crispasr_backend(whisper_models={"model": "model"})
    result = LocalNemotronPlugin(backend._host).diarize(DiarizationRequest("audio.wav"))
    assert result.extensions == evidence
    assert result.segments[0].extensions["example-plugin"]["score"] == 0.9
    assert DiarizationResult.from_mapping(result.to_mapping(seconds=True), seconds=True) == result

    context.messages = [{"type": "result", "ok": True}]
    backend.transcribe(TranscriptionRequest(
        "audio.wav", ModelRef(LOCAL_CRISPASR_BACKEND, "model"), diarization=result,
    ), on_segment=lambda segment: None)
    assert context.process.args[0]["diarization"] == result.to_mapping()


def test_extension_data_must_be_portable():
    with pytest.raises(ValueError, match="JSON-compatible"):
        DiarizationResult(extensions={"backend": object()})
    assert TranscriptionRequest("audio.wav", ModelRef("backend", "model")).diarization is None


@pytest.mark.parametrize("mark_chunk_boundaries", [False, True])
def test_plugin_device_settings_reach_each_worker(monkeypatch, tmp_path, mark_chunk_boundaries):
    from noScribe.plugins.factory import create_builtin_registry
    from noScribe.plugins.settings import PluginSettingsStore

    store = PluginSettingsStore(tmp_path)
    store.save("local-crispasr", {"device": "cpu", "cpu_threads": 2,
                                 "mark_chunk_boundaries": mark_chunk_boundaries})
    store.save("local-nemotron", {"device": "cuda"})
    registry = create_builtin_registry({"model": "model"}, LocalWorkerSettings(), tmp_path)
    context = _FakeContext([{"type": "result", "ok": True}])
    monkeypatch.setattr(inference, "start_worker", context.start_worker)
    registry.transcribe(TranscriptionRequest("audio.wav", ModelRef(LOCAL_CRISPASR_BACKEND, "model")),
                        on_segment=lambda segment: None)
    assert context.process.args[0]["device"] == "cpu"
    assert context.process.args[0]["cpu_threads"] == 2
    assert context.process.args[0]["mark_chunk_boundaries"] is mark_chunk_boundaries
    registry.diarize(DiarizationRequest("audio.wav", num_speakers=2))
    assert context.process.args[0]["device"] == "cuda"
    assert "num_speakers" not in context.process.args[0]


def test_local_backend_preserves_worker_error_trace(monkeypatch):
    context = _FakeContext(
        [
            {
                "type": "result",
                "ok": False,
                "error": "model failed",
                "trace": "worker traceback",
            }
        ]
    )
    monkeypatch.setattr(inference, "start_worker", context.start_worker)

    with pytest.raises(inference.WorkerError) as caught:
        LocalNemotronPlugin(inference.LocalInferenceBackend()).diarize(
            DiarizationRequest("audio.opus")
        )

    assert caught.value.message == "model failed"
    assert caught.value.trace == "worker traceback"
    assert context.process.closed
    assert context.queue.closed


def test_cpu_override_is_scoped_to_one_worker_call(monkeypatch):
    context = _FakeContext([{'type': 'state', 'device': 'cpu', 'stage': 'transcription'},
                            {'type': 'result', 'ok': True}])
    monkeypatch.setattr(inference, "start_worker", context.start_worker)
    backend = _crispasr_backend(whisper_models={'model': 'models/model'})
    request = TranscriptionRequest('audio.wav', ModelRef(LOCAL_CRISPASR_BACKEND, 'model'))
    backend.transcribe(request, on_segment=lambda _: None, device_override='cpu')
    assert context.process.args[0]['device'] == 'cpu'
    assert backend.settings.device == 'auto'
    context.messages = [{'type': 'result', 'ok': True}]
    backend.transcribe(request, on_segment=lambda _: None)
    assert context.process.args[0]['device'] == 'auto'
    plugin = LocalNemotronPlugin(backend._host)
    plugin.diarize(DiarizationRequest('audio.wav'), device_override='cpu')
    assert context.process.args[0]['device'] == 'cpu'
    assert plugin.settings.device == 'auto'
    plugin.diarize(DiarizationRequest('audio.wav'))
    assert context.process.args[0]['device'] == 'auto'


def test_silent_worker_timeout_and_hard_kill(monkeypatch):
    from unittest.mock import Mock

    class StuckProcess:
        exitcode = None

        def __init__(self):
            self.alive = True
            self.terminate = Mock()
            self.close = Mock()

        def is_alive(self):
            return self.alive

        def join(self, timeout):
            assert timeout is not None

        def kill(self):
            self.alive = False

    process = StuckProcess()
    result_queue = _FakeQueue([])
    monkeypatch.setattr(inference, "start_worker", lambda *args: (process, result_queue))
    backend = _crispasr_backend(
        {"model": "model"}, LocalWorkerSettings(worker_idle_timeout_seconds=0.01))
    with pytest.raises(inference.WorkerError) as error:
        backend.transcribe(TranscriptionRequest("audio.wav", ModelRef(LOCAL_CRISPASR_BACKEND, "model")),
                           on_segment=lambda _: None)
    assert error.value.classification == "worker_timeout"
    process.terminate.assert_called_once()
    process.close.assert_called_once()
    assert not process.alive and result_queue.closed


def _unresponsive_worker(_args, queue):
    import time
    queue.put({"type": "state", "device": "cpu", "stage": "transcription"})
    time.sleep(60)


def test_real_silent_child_is_reaped():
    import multiprocessing as mp

    before = {child.pid for child in mp.active_children()}
    backend = _crispasr_backend(
        settings=LocalWorkerSettings(worker_idle_timeout_seconds=3))
    with pytest.raises(inference.WorkerError) as error:
        backend._host.run_diarization_worker(_unresponsive_worker, {"device": "cpu"})
    assert error.value.classification == "worker_timeout"
    assert {child.pid for child in mp.active_children()} <= before


@pytest.mark.parametrize("failure_mode", ["none", "same", "later"])
def test_cuda_window_recovery_keeps_committed_segments(monkeypatch, failure_mode):
    failed_sample = 2800000
    next_sample = 8400000
    failure = {
        "type": "result", "ok": False, "device": "cuda", "stage": "transcription",
        "classification": "gpu_runtime", "error": "access violation",
        "retry_window": {"sample": failed_sample, "previous": "."},
    }

    def segment(start, text):
        return {"type": "segment", "segment": {"start": start, "end": start + 1, "text": text}}

    attempts = [[segment(0, "Ja, ja."), failure]]
    final = {"type": "result", "ok": True, "info": {"duration": 700, "language": "de"}}
    if failure_mode == "same":
        attempts.append([failure])
    else:
        resumed = [segment(175, " Wiederholung."), segment(350, " Ja, ja.")]
        if failure_mode == "later":
            resumed.append(dict(failure, retry_window={"sample": next_sample, "previous": "."}))
        else:
            resumed.extend([segment(525, " Ende."), final])
        attempts.append(resumed)
    if failure_mode == "later":
        attempts.append([segment(525, " Ende."), final])
    processes = []
    arguments = []

    def start_worker(context, target, args):
        if processes:
            assert processes[-1].closed
        arguments.append(dict(args))
        process, queue = _FakeContext(attempts.pop(0)).start_worker(context, target, args)
        processes.append(process)
        return process, queue

    monkeypatch.setattr(inference, "start_worker", start_worker)
    backend = _crispasr_backend({"precise": "models/precise/model.gguf"})
    request = TranscriptionRequest("audio.wav", ModelRef(LOCAL_CRISPASR_BACKEND, "precise"))
    emitted = []
    if failure_mode == "same":
        with pytest.raises(inference.WorkerError) as error:
            backend.transcribe(request, on_segment=emitted.append)
        assert error.value.allows_cpu_retry
        assert len(processes) == 2
        assert [s.text for s in emitted] == ["Ja, ja."]
    else:
        result = backend.transcribe(request, on_segment=emitted.append)
        assert result.duration == 700
        assert [s.text for s in emitted] == ["Ja, ja.", " Wiederholung.", " Ja, ja.", " Ende."]
        assert [s.start for s in emitted] == [0, 175, 350, 525]
        assert len(processes) == (3 if failure_mode == "later" else 2)
        if failure_mode == "later":
            assert arguments[2]["resume_sample"] == next_sample
    assert arguments[1]["device"] == "cuda"
    assert arguments[1]["resume_sample"] == failed_sample
    assert arguments[1]["resume_previous"] == "."
    assert all(process.closed for process in processes)


def _simulated_cuda_worker(args, queue):
    import time

    sample = args.get("resume_sample", 0)
    if "resume_sample" not in args:
        queue.put({"type": "segment", "segment": {"start": 0, "end": 1, "text": "Ja."}})
        queue.put({"type": "result", "ok": False, "device": "cuda",
                   "stage": "transcription", "classification": "gpu_runtime",
                   "error": "access violation",
                   "retry_window": {"sample": 2800000, "previous": "."}})
        time.sleep(60)  # Simulate the native close() that never returns.
    else:
        for start in range(sample // 16000, 540, 175):
            queue.put({"type": "segment", "segment": {"start": start, "end": start + 1,
                                                    "text": " Ja."}})
        queue.put({"type": "result", "ok": True, "info": {"duration": 540}})


def test_fresh_os_processes_after_native_cleanup_hang(monkeypatch):
    import multiprocessing as mp
    import time

    monkeypatch.setattr("noScribe.plugins.local_crispasr.worker.whisper_proc_entrypoint", _simulated_cuda_worker)
    before = {child.pid for child in mp.active_children()}
    start = time.monotonic()
    backend = _crispasr_backend(
        {"precise": "models/precise/model.gguf"},
        LocalWorkerSettings(worker_idle_timeout_seconds=20))
    emitted = []
    request = TranscriptionRequest("audio.wav", ModelRef(LOCAL_CRISPASR_BACKEND, "precise"))
    assert backend.transcribe(request, on_segment=emitted.append).duration == 540
    assert [s.start for s in emitted] == [0, 175, 350, 525]
    assert time.monotonic() - start < 60
    assert {child.pid for child in mp.active_children()} <= before
