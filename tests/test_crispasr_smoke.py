"""Opt-in native test. Uses local assets, no network or private audio."""
import os
from pathlib import Path

import pytest

from noScribe.audio.convert import ToFlac
from noScribe.server.config import ServerConfig
from noScribe.server.jobs import JobSnapshot, JobState, JobTask
from noScribe.server.processor import RegistryWorkflowProcessor, create_server_registry
from noScribe.plugins.settings import PluginSettingsStore


@pytest.mark.skipif(not os.environ.get("NOSCRIBE_TEST_ASR"), reason="requires installed GGUFs")
@pytest.mark.parametrize("model", ["fast", "precise"])
def test_server_alignment(tmp_path, model):
    path = tmp_path / "audio.flac"
    with ToFlac(Path(__file__).parent / "data" / "interview.mp3", path) as converter:
        converter.stop_after(70000)
        while converter.convert():
            pass
    PluginSettingsStore(tmp_path / "settings").save("local-crispasr", {
        "device": os.environ.get("NOSCRIBE_TEST_ASR_DEVICE", "cpu"),
    })
    processor = RegistryWorkflowProcessor(create_server_registry(ServerConfig(
        runtime_dir=tmp_path / "runtime", plugin_settings_dir=tmp_path / "settings")))
    task = JobTask("transcription", "local-crispasr/" + model,
                   {"language": "de", "include_disfluencies": True})
    events = []
    try:
        processor.validate_tasks((task,))
        processor.process(JobSnapshot("test", JobState.RUNNING, 0, (task,), path.name, path.stat().st_size),
                          path, events.append, lambda: False)
    finally:
        processor.close()
    segments = [e["segment"] for e in events if e["type"] == "segment"]
    assert len(segments) >= 3
    assert 10 < segments[0]["start"] < 15
    assert 64 < segments[-1]["end"] <= 70.1
    for segment in segments:
        assert "".join(w["word"] for w in segment["words"]) == segment["text"]
    words = [w for s in segments for w in s["words"]]
    assert all(0 <= w["start"] <= w["end"] <= 70.1 and w["prob"] is None for w in words)
    assert all(a["start"] <= b["start"] for a, b in zip(words, words[1:]))
    assert any(33 <= w["start"] <= 37 for w in words)
