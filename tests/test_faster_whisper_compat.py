"""Local and server discovery plus an opt-in real CTranslate2 transcription."""
import os
from pathlib import Path
import struct
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from noScribe.asr_assets import BUNDLED, WHISPER_MODEL_ID, WHISPER
from noScribe.audio.convert import ToFlac
from noScribe.server.config import ServerConfig
from noScribe.server.jobs import JobSnapshot, JobState, JobTask
from noScribe.server.processor import RegistryWorkflowProcessor, create_server_registry
from noScribe.server.processor import discover_whisper_models
from noScribe.transcription import WhisperModelManager, engine


def _directory(folder):
    folder.mkdir()
    (folder / "model.bin").write_bytes(struct.pack("<IH", 6, 12) + b"WhisperSpec\0")
    for filename in ("vocabulary.json", "config.json", "tokenizer.json"):
        (folder / filename).write_text("{}")
    return folder


def test_mixed_catalogue(tmp_path, monkeypatch):
    monkeypatch.setattr("noScribe.transcription.ROOT", None)
    custom = _directory(tmp_path / "Interview DE")
    for name in (*BUNDLED, WHISPER_MODEL_ID):
        _directory(tmp_path / name)
    ggml = tmp_path / WHISPER.filename
    ggml.write_bytes(struct.pack("<4sii36x", b"lmgg", 51866, 1500))
    expected = {"Interview DE": str(custom), WHISPER_MODEL_ID: str(ggml)}
    assert discover_whisper_models(tmp_path) == expected
    local = WhisperModelManager(tmp_path).get_installed_models()
    assert {k: str(v.path) for k, v in local.items()} == expected
    registry = create_server_registry(ServerConfig(
        runtime_dir=tmp_path / "runtime", plugin_settings_dir=tmp_path / "settings",
        whisper_models_dir=tmp_path))
    try:
        models = {m.ref.model_id: m for m in registry.list_models("transcription")}
        assert models["Interview DE"].engine == "faster-whisper"
        assert models["Interview DE"].ref.backend_id == "local-faster-whisper"
        assert models[WHISPER_MODEL_ID].engine == "whisper"
        assert models[WHISPER_MODEL_ID].ref.backend_id == "local-crispasr"
        assert "multilingual" in models["Interview DE"].capabilities
    finally:
        registry.close()


@pytest.mark.parametrize("filename", ["tokenizer.json", "config.json", "vocabulary.json", "model.bin"])
def test_incomplete_or_unrelated_models_are_ignored(tmp_path, filename):
    folder = _directory(tmp_path / "custom")
    (folder / filename).unlink()
    assert engine(folder) is None
    other = _directory(tmp_path / "translation")
    (other / "model.bin").write_bytes(b"not a Whisper model")
    (_directory(tmp_path / "broken") / "config.json").write_text("bad")
    assert discover_whisper_models(tmp_path) == {}


@pytest.mark.parametrize("requested,expected", [
    ("auto", "cuda"), ("cpu", "cpu"), ("metal", "cpu"), ("vulkan", "cpu"),
])
def test_compatibility_worker(tmp_path, monkeypatch, requested, expected):
    from noScribe.plugins.local_faster_whisper.worker import whisper_proc_entrypoint

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("PATH", os.environ["PATH"])
    monkeypatch.setattr("ctranslate2.get_cuda_device_count", lambda: 1)
    factory = Mock()
    monkeypatch.setattr("faster_whisper.WhisperModel", factory)
    model = factory.return_value
    model.model.device = expected
    model.feature_extractor.sampling_rate = 16000
    word = SimpleNamespace(word=" ja", start=1.0, end=1.5, probability=0.8)
    segment = SimpleNamespace(text=" ja", start=1.0, end=1.5, words=[word])
    model.transcribe.return_value = ([segment], SimpleNamespace(
        language="de", language_probability=0.9, duration=2))
    folder = _directory(tmp_path / "custom")
    queue = Queue()
    whisper_proc_entrypoint(dict(device=requested, language="de", model_path=folder,
                                 audio_path="test.wav", include_disfluencies=True), queue)
    assert queue.queue[-1]["ok"], queue.queue[-1]
    factory.assert_called_once_with(str(folder), device=expected, compute_type="auto",
                                    cpu_threads=4, local_files_only=True)
    options = model.transcribe.call_args.kwargs
    assert options["beam_size"] == 5 and options["word_timestamps"] and options["vad_filter"]
    assert options["hotwords"]
    assert [m["segment"]["words"] for m in queue.queue if m["type"] == "segment"] == [
        [dict(word=" ja", start=1.0, end=1.5, prob=0.8)]]


@pytest.mark.skipif(not os.getenv("NOSCRIBE_TEST_CT2"), reason="requires local Whisper model")
def test_server_offline_ct2(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    folder = Path(os.environ["NOSCRIBE_TEST_CT2"]).resolve()
    audio = tmp_path / "audio.flac"
    with ToFlac(Path(__file__).parent / "data" / "interview.mp3", audio) as converter:
        converter.stop_after(25000)
        while converter.convert():
            pass
    processor = RegistryWorkflowProcessor(create_server_registry(ServerConfig(
        runtime_dir=tmp_path / "runtime", plugin_settings_dir=tmp_path / "settings",
        whisper_models_dir=folder.parent)))
    task = JobTask("transcription", "local-faster-whisper/" + folder.name, {"language": "auto"})
    events = []
    try:
        processor.validate_tasks((task,))
        processor.process(JobSnapshot("test", JobState.RUNNING, 0, (task,), audio.name,
                                      audio.stat().st_size), audio, events.append, lambda: False)
    finally:
        processor.close()
    assert any("faster-whisper" in e.get("msg", "") for e in events)
    assert any(e.get("pct") == 100 for e in events)
    assert any(e.get("info", {}).get("language") == "de" for e in events)
    words = [w for e in events if e["type"] == "segment" for w in e["segment"]["words"]]
    assert words and all(0 <= w["start"] <= w["end"] <= 25.1 and 0 <= w["prob"] <= 1
                         for w in words)
