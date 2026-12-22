"""Long-form audio and alignment invariants shared by desktop and server."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from noScribe.asr_assets import Asset, BUNDLED
from noScribe.plugins.local_crispasr.runtime import RATE, configure, segments, windows, select_device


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


@pytest.mark.parametrize("space", [" ", "\u00a0", "\u202f"])
def test_french_punctuation_spacing_preserves_original_text_and_times(space):
    text = " Dans cet ordre d’idées" + space + "? Oui, oui."
    words = [SimpleNamespace(text=t, start=i, end=i + 0.5)
             for i, t in enumerate(["Dans", "cet", "ordre", "d’idées?", "Oui,", "oui."])]
    parts = list(segments(text, words, 35, "fr"))
    timed = [w for p in parts for w in p["words"]]
    assert "".join(w["word"] for w in timed) == text
    assert timed[3] == dict(word=" d’idées" + space + "?", start=38, end=38.5, prob=None)
    assert all(w["start"] == 35 + i and w["end"] == 35 + i + 0.5
               for i, w in enumerate(timed))


def test_spacing_tolerance_rejects_missing_recognized_words():
    words = [SimpleNamespace(text=t, start=i, end=i + 0.5)
             for i, t in enumerate(["Oui,", "oui."])]
    with pytest.raises(ValueError, match="does not match"):
        list(segments("Oui, vraiment oui.", words, 0, "fr"))


def test_invalid_download_leaves_no_model(tmp_path, monkeypatch):
    from io import BytesIO
    monkeypatch.setattr("noScribe.asr_assets.urlopen", lambda *a, **k: BytesIO(b"bad"))
    with pytest.raises(ValueError, match="SHA-256"):
        Asset("repo", "rev", "model.gguf", "bad").install(tmp_path)
    assert not list(tmp_path.iterdir())


def test_device_policy(monkeypatch):
    monkeypatch.setattr("noScribe.plugins.local_crispasr.runtime.devices", lambda _: [("vulkan", 2**30)])
    assert select_device(None, "auto", 2**28, print) == "vulkan"
    assert select_device(None, "cpu", 2**28, print) == "cpu"
    assert select_device(None, "auto", 2**31, print) == "cpu"

@pytest.mark.parametrize("backend,ok", [("cohere_v2", False), ("dolphin", True)])
def test_only_custom_models_can_use_segment_times(monkeypatch, tmp_path, backend, ok):
    from queue import Queue
    from noScribe.plugins.local_crispasr.worker import whisper_proc_entrypoint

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


@pytest.mark.parametrize("markers", [False, True])
def test_cuda_recovery_resumes_after_committed_sentence(monkeypatch, tmp_path, markers):
    from queue import Queue
    from noScribe.plugins.local_crispasr.worker import whisper_proc_entrypoint

    path = tmp_path / "long.wav"
    sf.write(path, np.random.default_rng(42).standard_normal(RATE * 410) * 0.1, RATE)
    monkeypatch.setattr("noScribe.plugins.local_crispasr.runtime.select_device", lambda *args: "cuda")
    monkeypatch.setattr("crispasr.set_gpu_backend", lambda *args: None)
    native = SimpleNamespace(text="Ja, ja. Weiter.", words=[
        SimpleNamespace(text="Ja,", start=10, end=40),
        SimpleNamespace(text="ja.", start=41, end=80),
        SimpleNamespace(text="Weiter.", start=170, end=171),
    ])
    model = Mock(backend="cohere_v2")
    model.transcribe.side_effect = [[native], OSError("exception: access violation reading 0x0000000000000000")]
    monkeypatch.setattr("crispasr.Session", Mock(return_value=model))
    messages = Queue()

    def close():
        assert messages.queue[-1]["retry_window"]["sample"] == 80 * RATE

    model.close.side_effect = close
    args = dict(device="cuda", model_path=path, audio_path=str(path), language="de",
                mark_chunk_boundaries=markers)
    whisper_proc_entrypoint(args, messages)
    failure = messages.queue[-1]
    assert not failure["ok"] and failure["classification"] == "gpu_runtime"
    emitted = [m["segment"] for m in messages.queue if m["type"] == "segment"]
    assert len(emitted) == 1
    assert emitted[0]["text"] == "Ja, ja." + (" |" if markers else "")
    assert "".join(w["word"] for w in emitted[0]["words"]) == emitted[0]["text"]
    assert emitted[0]["end"] == 80

    model = Mock(backend="cohere_v2")
    model.transcribe.return_value = [native]
    monkeypatch.setattr("crispasr.Session", Mock(return_value=model))
    messages = Queue()
    whisper_proc_entrypoint(dict(args, resume_sample=80 * RATE, resume_previous="."), messages)
    assert messages.queue[-1]["ok"]
    assert model.transcribe.call_count >= 2
    with sf.SoundFile(path) as source:
        source.seek(80 * RATE)
        expected = next(windows(source))[1]
    np.testing.assert_array_equal(model.transcribe.call_args_list[0].args[0], expected)
    resumed = [m["segment"] for m in messages.queue if m["type"] == "segment"]
    assert resumed[0]["text"] == " Ja, ja." + (" |" if markers else "")
    assert all("".join(w["word"] for w in segment["words"]) == segment["text"]
               for segment in resumed)
    assert resumed[0]["start"] == 90
    assert resumed[0]["end"] == 160
    assert all("Weiter." not in segment["text"] for segment in resumed[:-1])
