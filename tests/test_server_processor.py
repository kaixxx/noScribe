from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import av

from noScribe.inference import (
    DiarizationSegment,
    DiarizationResult,
    TranscriptionInfo,
    TranscriptionSegment,
    TranscriptionWord,
)
from noScribe.models import ModelDescriptor, ModelRef
from noScribe.server.jobs import JobSnapshot, JobState, JobTask
from noScribe.server.processor import (
    RegistryWorkflowProcessor,
    create_server_registry,
    discover_whisper_models,
    validate_uploaded_audio,
)
from noScribe.server.config import ServerConfig
from noScribe.audio.convert import ToFlac, ToOpus, ToWav
from noScribe.worker_errors import WorkerError, WorkerRetryError, error_result


class FakeRegistry:
    def __init__(self):
        self.calls = []
        self.cancelled = False

    def list_models(self, capability=None):
        models = [
            ModelDescriptor(
                ModelRef("local-crispasr", "precise"),
                "precise",
                "whisper",
                frozenset({"transcription", "word_timestamps"}),
            ),
            ModelDescriptor(
                ModelRef("local-pyannote", "default"),
                "Pyannote",
                "pyannote",
                frozenset({"diarization"}),
            ),
        ]
        if capability:
            return [model for model in models if capability in model.capabilities]
        return models

    def diarize(self, request, **callbacks):
        self.calls.append(("diarization", request))
        callbacks["on_progress"]("diarization", 50)
        return DiarizationResult((DiarizationSegment(500, 1750, "SPEAKER_00"),), {"test": {"evidence": [0.9]}})

    def transcribe(self, request, **callbacks):
        self.calls.append(("transcription", request))
        callbacks["on_segment"](TranscriptionSegment(
            0.5,
            1.5,
            " Hello",
            (TranscriptionWord("Hello", 0.5, 1.5, 0.9),),
        ))
        return TranscriptionInfo(duration=2.0, language="en")

    def cancel(self):
        self.cancelled = True

    def close(self):
        pass


@pytest.mark.parametrize('component', ['transcription', 'diarization'])
@pytest.mark.parametrize('device', ['auto', 'cuda', 'cpu'])
def test_server_gpu_retry_is_per_task_and_respects_explicit_device(component, device):
    registry = FakeRegistry()
    settings = SimpleNamespace(device=device)
    registry.get = lambda _: SimpleNamespace(settings=settings)
    devices = []

    def operation(request, **callbacks):
        devices.append(callbacks.get('device_override'))
        if callbacks.get('device_override') != 'cpu':
            if component == 'transcription':
                callbacks['on_segment'](TranscriptionSegment(0, 1, 'GPU partial'))
            raise WorkerError(error_result(RuntimeError('CUDA out of memory'), 'cuda', 'transcription'))
        if component == 'transcription':
            callbacks['on_segment'](TranscriptionSegment(0, 1, 'CPU replacement'))
            return TranscriptionInfo(duration=1)
        return DiarizationResult()

    setattr(registry, 'transcribe' if component == 'transcription' else 'diarize', operation)
    processor = RegistryWorkflowProcessor(registry)
    method = processor._transcribe if component == 'transcription' else processor._diarize
    model = 'local-crispasr/precise' if component == 'transcription' else 'local-pyannote/default'
    events = []
    task = JobTask(component, model)
    if device == 'auto':
        method(0, task, Path('audio.wav'), events.append, lambda: False)
        assert devices == [None, 'cpu']
        assert any(event['type'] == 'task_started' and event.get('retry') for event in events)
        method(0, task, Path('audio.wav'), events.append, lambda: False)
        assert devices == [None, 'cpu', None, 'cpu']
    else:
        with pytest.raises(WorkerError):
            method(0, task, Path('audio.wav'), events.append, lambda: False)
        assert devices == [None]
    assert settings.device == device


def test_server_preserves_both_errors_when_cpu_retry_fails():
    registry = FakeRegistry()
    registry.get = lambda _: SimpleNamespace(settings=SimpleNamespace(device='auto'))
    attempts = []

    def fail(request, **callbacks):
        device = 'cpu' if callbacks.get('device_override') == 'cpu' else 'cuda'
        attempts.append(device)
        raise WorkerError(error_result(RuntimeError('CUDA out of memory' if device == 'cuda' else 'CPU failed'),
                                       device, 'transcription'))

    registry.transcribe = fail
    processor = RegistryWorkflowProcessor(registry)
    with pytest.raises(WorkerRetryError) as caught:
        processor._transcribe(0, JobTask('transcription', 'local-crispasr/precise'),
                              Path('audio.wav'), lambda _: None, lambda: False)
    assert attempts == ['cuda', 'cpu']
    assert caught.value.gpu_error.device == 'cuda'
    assert caught.value.cpu_error.device == 'cpu'


def _job(tasks):
    return JobSnapshot(
        "job-1",
        JobState.RUNNING,
        0,
        tuple(tasks),
        "audio.flac",
        10,
    )


def test_processor_runs_diarization_then_transcription_with_one_audio(tmp_path):
    source = tmp_path / "audio.flac"
    source.write_bytes(b"flac")

    def fake_wav_converter(input_path, output_path):
        assert input_path == source
        output_path.write_bytes(b"wav")

    registry = FakeRegistry()
    processor = RegistryWorkflowProcessor(
        registry,
        wav_converter=fake_wav_converter,
        audio_validator=lambda _path, _limit: 2.0,
    )
    events = []
    processor.process(
        _job([
            JobTask("diarization", "local-pyannote/default", {"num_speakers": 2}),
            JobTask("transcription", "local-crispasr/precise", {"language": "en"}),
        ]),
        source,
        events.append,
        lambda: False,
    )

    assert [call[0] for call in registry.calls] == [
        "diarization",
        "transcription",
    ]
    assert registry.calls[0][1].audio_path.endswith(".wav")
    assert registry.calls[1][1].audio_path.endswith(".wav")
    assert registry.calls[1][1].diarization.extensions == {"test": {"evidence": [0.9]}}
    assert registry.calls[1][1].diarization.segments[0].start_ms == 500
    assert not source.with_suffix(".wav").exists()
    assert [event["type"] for event in events].count("task_result") == 2
    assert {
        "type": "progress", "task_index": 0, "operation": "diarization",
        "step": "diarization", "pct": 50,
    } in events
    diarization_result = next(
        event for event in events if event["type"] == "task_result"
        and event["operation"] == "diarization"
    )
    assert diarization_result["segments"] == [{
        "speaker": "SPEAKER_00", "start": 0.5, "end": 1.75
    }]
    assert diarization_result["extensions"] == {"test": {"evidence": [0.9]}}


def test_processor_catalogue_uses_stable_slash_qualified_ids():
    processor = RegistryWorkflowProcessor(
        FakeRegistry(), audio_validator=lambda _path, _limit: 2.0
    )

    assert [model["id"] for model in processor.list_models()] == [
        "local-crispasr/precise",
        "local-pyannote/default",
    ]


def test_processor_rejects_unknown_options(tmp_path):
    source = tmp_path / "audio.flac"
    source.write_bytes(b"flac")
    processor = RegistryWorkflowProcessor(
        FakeRegistry(),
        audio_validator=lambda _path, _limit: 2.0,
        wav_converter=lambda _source, target: target.write_bytes(b"wav"),
    )

    with pytest.raises(ValueError, match="Unsupported transcription options"):
        processor.process(
            _job([JobTask(
                "transcription", "local-crispasr/precise", {"device": "cuda"}
            )]),
            source,
            lambda _event: None,
            lambda: False,
        )


def test_model_discovery_ignores_incomplete_directories(tmp_path, monkeypatch):
    monkeypatch.setattr("crispasr.detect_backend_from_gguf", lambda path: "cohere_v2")
    complete = tmp_path / "precise"
    complete.mkdir()
    (complete / "cohere-transcribe-2-q5_k.gguf").write_bytes(b"model")
    (tmp_path / "incomplete").mkdir()

    assert discover_whisper_models(tmp_path) == {
        "precise": str((complete / "cohere-transcribe-2-q5_k.gguf").resolve())
    }


def test_flac_validator_checks_codec_and_duration(tmp_path):
    source = Path(__file__).parent / "data" / "interview.mp3"
    flac = tmp_path / "interview.flac"
    with ToFlac(source, flac) as converter:
        converter.stop_after(1000)
        while converter.convert():
            pass

    assert validate_uploaded_audio(flac, 2.0) == pytest.approx(1.0, abs=0.1)
    with pytest.raises(ValueError, match="duration limit"):
        validate_uploaded_audio(flac, 0.5)


def test_opus_validator_checks_container_codec_and_duration(tmp_path):
    source = Path(__file__).parent / "data" / "interview.mp3"
    opus = tmp_path / "interview.opus"
    with ToOpus(source, opus) as converter:
        converter.stop_after(1000)
        while converter.convert():
            pass

    assert validate_uploaded_audio(opus, 2.0) == pytest.approx(1.0, abs=0.1)
    with av.open(str(opus)) as container:
        assert container.streams.audio[0].channels == 1
    decoded = tmp_path / "interview.wav"
    with ToWav(opus, decoded) as converter:
        while converter.convert():
            pass
    with av.open(str(decoded)) as container:
        stream = container.streams.audio[0]
        assert stream.sample_rate == 16000
        assert stream.duration * stream.time_base == pytest.approx(1.0, abs=0.1)
    with pytest.raises(ValueError, match="duration limit"):
        validate_uploaded_audio(opus, 0.5)
    renamed = opus.rename(tmp_path / "interview.flac")
    with pytest.raises(ValueError, match="FLAC container"):
        validate_uploaded_audio(renamed, 2.0)


def test_server_workers_use_plugin_defaults_without_settings_files(tmp_path):
    from noScribe.plugins.local_crispasr.settings import CrispASRWorkerSettings
    from noScribe.plugins.local_nemotron.settings import NemotronWorkerSettings

    model = tmp_path / "precise"
    model.mkdir()
    registry = create_server_registry(ServerConfig(
        whisper_models_dir=tmp_path,
        runtime_dir=tmp_path / "runtime",
        plugin_settings_dir=tmp_path / "plugin-settings",
    ))

    whisper_host = registry.get("local-crispasr")._host
    nemotron = registry.get("local-nemotron")
    assert whisper_host is nemotron._host
    assert registry.get("local-crispasr").settings == CrispASRWorkerSettings()
    assert nemotron.settings == NemotronWorkerSettings()
