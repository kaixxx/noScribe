"""Long-form audio and alignment invariants shared by desktop and server."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from noScribe.asr_assets import Asset, BUNDLED
from noScribe.asr_runtime import RATE, configure, segments, windows, select_device


def test_windows_cover_source_exactly_once(tmp_path):
    path = tmp_path / "long.wav"
    samples = np.random.default_rng(42).standard_normal(RATE * 23).astype("float32")
    sf.write(path, samples, RATE, subtype="FLOAT")
    cursor = 0
    with sf.SoundFile(path) as source:
        for offset, chunk in windows(source, 10):
            assert offset == pytest.approx(cursor / RATE)
            assert len(chunk) <= 10 * RATE
            np.testing.assert_array_equal(chunk, samples[cursor:cursor + len(chunk)])
            cursor += len(chunk)
    assert cursor == len(samples)


@pytest.mark.parametrize("name,beam", [("fast", 1), ("precise", 5)])
@pytest.mark.parametrize("mode", ["verbatim", "clean"])
def test_cohere_policy(tmp_path, name, beam, mode):
    model = Mock(backend="cohere_v2")
    configure(model, tmp_path / BUNDLED[name].filename,
              dict(language="de", include_disfluencies=mode == "verbatim"))
    model.set_transcript_mode.assert_called_once_with(mode)
    model.set_beam_size.assert_called_once_with(beam)
    model.set_word_timestamps.assert_called_once_with(True)
    model.set_hotwords.assert_not_called()


def test_language_guard(tmp_path):
    with pytest.raises(ValueError, match="Whisper"):
        configure(Mock(backend="cohere_v2"), tmp_path, dict(language="uk"))


def test_repetitions_offsets_and_sentence_boundaries():
    text = "Ja, ja, ähm. Wirklich?"
    words = [SimpleNamespace(text=t, start=i, end=i + 0.5) for i, t in enumerate(text.split())]
    parts = list(segments(text, words, 35, "de"))
    assert [part["text"] for part in parts] == ["Ja, ja, ähm.", " Wirklich?"]
    result = [word for part in parts for word in part["words"]]
    assert "".join(w["word"] for w in result) == text
    assert all(w["prob"] is None for w in result)
    assert parts[0]["start"] == 35 and parts[-1]["end"] == 38.5


@pytest.mark.parametrize("words", [[], [SimpleNamespace(text="Hi", start=None, end=None)]])
def test_missing_alignment_is_not_fabricated(words):
    with pytest.raises(ValueError):
        list(segments("Hi", words, 0, "en"))


def test_invalid_download_leaves_no_model(tmp_path, monkeypatch):
    from io import BytesIO
    monkeypatch.setattr("noScribe.asr_assets.urlopen", lambda *a, **k: BytesIO(b"bad"))
    with pytest.raises(ValueError, match="SHA-256"):
        Asset("repo", "rev", "model.gguf", "bad").install(tmp_path)
    assert not list(tmp_path.iterdir())


def test_device_policy(monkeypatch):
    monkeypatch.setattr("noScribe.asr_runtime.devices", lambda _: [("vulkan", 2**30)])
    assert select_device(None, "auto", 2**28, print) == "vulkan"
    assert select_device(None, "cpu", 2**28, print) == "cpu"
    assert select_device(None, "auto", 2**31, print) == "cpu"

@pytest.mark.parametrize("backend,ok", [("cohere_v2", False), ("dolphin", True)])
def test_only_custom_models_can_use_segment_times(monkeypatch, tmp_path, backend, ok):
    from queue import Queue
    from noScribe.crispasr_mp_worker import whisper_proc_entrypoint

    path = tmp_path / "test.wav"
    sf.write(path, np.zeros(2 * RATE), RATE)
    model = Mock(backend=backend)
    model.transcribe.return_value = [SimpleNamespace(text="Hello.", start=0.1, end=1.5, words=[])]
    session = Mock(return_value=model)
    monkeypatch.setattr("crispasr.Session", session)
    messages = Queue()
    whisper_proc_entrypoint(dict(device="cpu", model_path=path, audio_path=str(path)), messages)
    session.assert_called_once()
    model.close.assert_called_once()
    assert messages.queue[-1]["ok"] is ok
    if ok:
        assert [m["segment"] for m in messages.queue if m["type"] == "segment"] == [
            dict(text="Hello.", start=0.1, end=1.5, words=[])]
        assert any("less precise" in m.get("msg", "") for m in messages.queue)


def test_cuda_access_violation_is_reported_before_close_and_resume_keeps_offsets(monkeypatch, tmp_path):
    from contextlib import contextmanager
    from queue import Queue
    from noScribe.crispasr_mp_worker import whisper_proc_entrypoint

    path = tmp_path / "long.wav"
    sf.write(path, np.random.default_rng(42).standard_normal(RATE * 23) * 0.1, RATE)
    with sf.SoundFile(path) as source:
        expected = list(windows(source, 10))
    monkeypatch.setattr("noScribe.asr_runtime.windows", lambda source, _: windows(source, 10))
    def select_device(_crisp, _requested, _size, log):
        log("Available RAM: 8094 MiB")
        log("cuda: 11250 MiB free")
        return "cuda"

    @contextmanager
    def native_diagnostics(log):
        yield
        log("Native model configuration")

    monkeypatch.setattr("noScribe.asr_runtime.select_device", select_device)
    monkeypatch.setattr("noScribe.asr_runtime.native_diagnostics", native_diagnostics)
    monkeypatch.setattr("crispasr.set_gpu_backend", lambda *args: None)
    native = SimpleNamespace(text="Ja, ja.", words=[
        SimpleNamespace(text="Ja,", start=0.1, end=0.3),
        SimpleNamespace(text="ja.", start=0.4, end=0.6),
    ])
    model = Mock(backend="cohere_v2")
    model.transcribe.side_effect = [[native], OSError("exception: access violation reading 0x0000000000000000")]
    monkeypatch.setattr("crispasr.Session", Mock(return_value=model))
    messages = Queue()
    # In the real failure close hangs. The error must already be in the
    # parent channel before we attempt any native cleanup.
    model.close.side_effect = lambda: (
        messages.queue[-1]["retry_window"]["sample"] == round(expected[1][0] * RATE)
        or pytest.fail("Native error was not reported before close")
    )
    args = dict(device="cuda", model_path=path, audio_path=str(path), language="de")
    whisper_proc_entrypoint(args, messages)
    failure = messages.queue[-1]
    assert not failure["ok"] and failure["classification"] == "gpu_runtime"
    assert failure["retry_window"]["previous"] == "."
    emitted = [m["segment"] for m in messages.queue if m["type"] == "segment"]
    assert len(emitted) == 1
    startup_logs = [m for m in messages.queue if m["type"] == "log"]
    assert [m["msg"] for m in startup_logs[:4]] == [
        "Available RAM: 8094 MiB", "cuda: 11250 MiB free",
        "Native model configuration", "CrispASR: cohere_v2, device=cuda",
    ]
    assert all(m["level"] == "debug" for m in startup_logs)

    model = Mock(backend="cohere_v2")
    model.transcribe.return_value = [native]
    monkeypatch.setattr("crispasr.Session", Mock(return_value=model))
    resume = failure["retry_window"]
    messages = Queue()
    whisper_proc_entrypoint(dict(args, resume_sample=resume["sample"],
                                resume_previous=resume["previous"]), messages)
    result = messages.queue[-1]
    assert result["ok"]
    assert len(model.transcribe.call_args_list) == len(expected) - 1
    for call, (_, pcm) in zip(model.transcribe.call_args_list, expected[1:]):
        np.testing.assert_array_equal(call.args[0], pcm)
    resumed = [m["segment"] for m in messages.queue if m["type"] == "segment"]
    assert len(resumed) == len(expected) - 1
    for segment, (offset, _) in zip(resumed, expected[1:]):
        assert segment == dict(start=offset + 0.1, end=offset + 0.6,
                               text=" Ja, ja.", words=[
                                   dict(word=" Ja,", start=offset + 0.1,
                                        end=offset + 0.3, prob=None),
                                   dict(word=" ja.", start=offset + 0.4,
                                        end=offset + 0.6, prob=None)])
    resume_logs = [m for m in messages.queue if m["type"] == "log"]
    assert len(resume_logs) == len(expected) - 1
    assert all(m["level"] == "debug" and m["msg"].startswith("CrispASR: decoding audio")
               for m in resume_logs)
