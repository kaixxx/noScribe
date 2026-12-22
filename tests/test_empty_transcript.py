"""Empty results fail without saving; meaningful partial transcripts survive."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import yaml

pytest.importorskip("tkinter")

import noScribe.main as m
from noScribe.models import ModelRef
from noScribe.inference import (
    DiarizationResult, DiarizationSegment, InferenceWorkflowResult, TranscriptionInfo,
    TranscriptionSegment, TranscriptionWord,
)


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "config_dir", str(tmp_path))
    monkeypatch.setattr(m, "config", {})
    monkeypatch.setattr(m, "pause_boundaries", lambda *args: (3, []))
    messages = yaml.safe_load(
        (Path(m.__file__).parent.parent / "trans/noScribe.en.yml").read_text(encoding="utf-8")
    )["en"]
    monkeypatch.setattr(m, "t", lambda key, **kwargs: messages.get(key, key))
    instance = m.HeadlessApp()
    instance.logs = []
    monkeypatch.setattr(instance, "log", lambda *args, **kwargs: None)
    monkeypatch.setattr(instance, "logn", lambda text="", *args, **kwargs: instance.logs.append(text))
    monkeypatch.setattr(instance, "set_progress", lambda *args: None)
    monkeypatch.setattr(instance, "update_queue_table", lambda: None)
    monkeypatch.setattr(instance, "update_queue_controls", lambda: None)
    monkeypatch.setattr(instance, "_run_diarize_subprocess", lambda *args: [
        DiarizationSegment(0, 3000, "SPEAKER_00")
    ])
    return instance


def _job(tmp_path, suffix="html", detection="none", name="transcript"):
    audio = tmp_path / "silence.wav"
    sf.write(audio, np.zeros(16000 * 3, dtype=np.int16), 16000)
    return m.create_transcription_job(
        audio_file=str(audio), transcript_file=str(tmp_path / f"{name}.{suffix}"),
        speaker_detection=detection, timestamps=True, pause=1, cli_mode=True,
    )


def _segment(text, start=1.0):
    return TranscriptionSegment(start, start + 0.5, text)

@pytest.mark.parametrize("suffix", ["html", "txt", "vtt"])
@pytest.mark.parametrize("detection", ["none", "auto"])
@pytest.mark.parametrize("texts", [[], ["", " \t\n ", "\u2003"]])
def test_empty_result_fails_without_saving(app, tmp_path, monkeypatch, suffix, detection, texts):
    def whisper(path, job, on_segment, diarization=None):
        for text in texts:
            on_segment(_segment(text))
        return {}

    monkeypatch.setattr(app, "_run_whisper_subprocess_stream", whisper)
    job = _job(tmp_path, suffix, detection)
    app.queue.add_job(job)
    app.transcription_worker()

    assert job.status == m.JobStatus.ERROR
    assert "No text was recognized" in job.error_message
    assert not job.has_partial_transcript
    assert not Path(job.transcript_file).exists()
    assert not job.speaker_name_map
    assert not any("Saved to:" in line or "Transcription finished" in line for line in app.logs)


@pytest.mark.parametrize("texts", [[], ["", " \t\n ", "\u2003"], [" Hello"]])
def test_combined_workflow_handles_empty_and_valid_results(app, tmp_path, monkeypatch, texts):
    monkeypatch.setattr(app.inference_backend, "supports_workflow", lambda *args: True)
    monkeypatch.setattr(app.inference_backend, "get_model", lambda ref: SimpleNamespace(engine="pyannote"))

    def run_workflow(request, **callbacks):
        assert request.audio_path.endswith(".flac")
        callbacks["on_diarization_result"]([DiarizationSegment(0, 3000, "SPEAKER_00")])
        for text in texts:
            callbacks["on_transcription_segment"](_segment(text))
        return InferenceWorkflowResult(transcription_info=TranscriptionInfo())

    monkeypatch.setattr(app.inference_backend, "run_workflow", run_workflow)
    job = _job(tmp_path, detection="auto")
    job.transcription_model = ModelRef("test-server", "whisper")
    job.diarization_model = ModelRef("test-server", "pyannote")
    monkeypatch.setattr(m, "remote_audio_suffix", lambda *args: ".flac")
    app.queue.add_job(job)
    app.transcription_worker()

    meaningful = any(text.strip() for text in texts)
    assert job.status == (m.JobStatus.FINISHED if meaningful else m.JobStatus.ERROR)
    assert Path(job.transcript_file).exists() is meaningful
    if meaningful:
        assert "Hello" in Path(job.transcript_file).read_text(encoding="utf-8")
    else:
        assert "No text was recognized" in job.error_message
        assert not job.has_partial_transcript


def test_empty_job_does_not_open_editor(app, tmp_path, monkeypatch):
    app._headless = False
    monkeypatch.setattr(app, "_run_whisper_subprocess_stream", lambda *args, **kwargs: {})
    monkeypatch.setattr(app, "launch_editor", lambda *args: pytest.fail("Empty job opened editor"))
    app.queue.add_job(_job(tmp_path))
    app.transcription_worker()
    assert app.queue.jobs[0].status == m.JobStatus.ERROR


def test_batch_continues_after_empty_job(app, tmp_path, monkeypatch):
    empty = _job(tmp_path, name="empty")
    valid = _job(tmp_path, name="valid")

    def whisper(path, job, on_segment, diarization=None):
        if job is valid:
            on_segment(_segment(" Hello"))
        return {}

    monkeypatch.setattr(app, "_run_whisper_subprocess_stream", whisper)
    app.queue.add_job(empty)
    app.queue.add_job(valid)
    app.transcription_worker()
    assert empty.status == m.JobStatus.ERROR
    assert not Path(empty.transcript_file).exists()
    assert valid.status == m.JobStatus.FINISHED
    assert "Hello" in Path(valid.transcript_file).read_text(encoding="utf-8")

@pytest.mark.parametrize("suffix", ["html", "txt", "vtt"])
@pytest.mark.parametrize("canceled", [False, True])
def test_failed_or_canceled_job_keeps_real_partial_text(app, tmp_path, monkeypatch, suffix, canceled):
    def whisper(path, job, on_segment, diarization=None):
        on_segment(_segment(" Hello"))
        on_segment(_segment(" \t ", start=2.0))
        if canceled:
            app.cancel = True
            raise RuntimeError(m.t("err_user_cancelation"))
        raise RuntimeError("worker died")

    monkeypatch.setattr(app, "_run_whisper_subprocess_stream", whisper)
    job = _job(tmp_path, suffix)
    app.queue.add_job(job)
    app.transcription_worker()
    assert job.status == (m.JobStatus.CANCELED if canceled else m.JobStatus.ERROR)
    assert job.has_partial_transcript
    assert "Hello" in Path(job.transcript_file).read_text(encoding="utf-8")


def test_empty_cli_result_returns_failure(app, tmp_path, monkeypatch, capsys):
    job = _job(tmp_path)
    # The worker is mocked, so this test must not depend on installed models.
    monkeypatch.setattr(app, "transcription_models", {str(job.transcription_model): "Test model"})
    monkeypatch.setattr(app, "_run_whisper_subprocess_stream", lambda *args, **kwargs: {})
    monkeypatch.setattr(m, "HeadlessApp", lambda: app)
    monkeypatch.setattr(m, "create_job_from_cli_args", lambda args: job)

    assert m.run_cli_mode(SimpleNamespace(model="")) == 1
    output = capsys.readouterr().out
    assert "No text was recognized" in output
    assert "Output saved to:" not in output
    assert not Path(job.transcript_file).exists()


@pytest.mark.parametrize("detection", ["none", "auto"])
def test_segment_logs_metadata_without_text(app, tmp_path, monkeypatch, capsys, detection):
    # Exercise the actual file logging as well as the live output.
    monkeypatch.setattr(app, "log", m.App.log.__get__(app))
    monkeypatch.setattr(app, "logn", m.App.logn.__get__(app))
    text = " Confidential interview content."

    def detect_pauses(*args):
        log = (tmp_path / "log" / "transcript.log").read_text(encoding="utf-8")
        assert "Voice activity detection..." in log
        assert "Loading ASR" not in log
        return 3, []

    monkeypatch.setattr(m, "pause_boundaries", detect_pauses)

    def whisper(path, job, on_segment, diarization=None):
        on_segment(_segment(text, start=2.0))
        on_segment(_segment(" \t ", start=2.0))
        return {}

    monkeypatch.setattr(app, "_run_whisper_subprocess_stream", whisper)
    job = _job(tmp_path, detection=detection)
    app.queue.add_job(job)
    app.transcription_worker()

    assert job.status == m.JobStatus.FINISHED
    live_output = capsys.readouterr().out
    transcript = Path(job.transcript_file).read_text(encoding="utf-8")
    assert text.strip() in live_output
    assert text.strip() in transcript
    assert "(..)" in live_output
    assert "(..)" in transcript
    assert live_output.index("Voice activity detection...") < live_output.index("Loading ASR")
    log = (tmp_path / "log" / "transcript.log").read_text(encoding="utf-8")
    assert text.strip() not in log
    assert "(..)" not in log
    assert log.index("Voice activity detection...") < log.index("Loading ASR")
    segments = [line for line in log.splitlines() if line.startswith("Segment received:")]
    assert segments == [
        f"Segment received: start=00:00:02.000 end=00:00:02.500 chars={len(text)}"
    ]


def test_local_cpu_retry_restarts_document_and_next_job_uses_gpu(app, tmp_path, monkeypatch):
    from noScribe.worker_errors import WorkerError, error_result
    settings = app.inference_backend.get('local-crispasr').settings
    settings.device = 'auto'
    attempts = []

    def whisper(path, job, on_segment, diarization=None):
        attempts.append(job.whisper_cpu_fallback)
        if not job.whisper_cpu_fallback:
            on_segment(_segment(' GPU partial'))
            raise WorkerError(error_result(RuntimeError('CUDA out of memory'), 'cuda', 'transcription'))
        on_segment(_segment(' CPU replacement'))
        return {}

    monkeypatch.setattr(app, '_run_whisper_subprocess_stream', whisper)
    jobs = [_job(tmp_path, name='one'), _job(tmp_path, name='two')]
    for job in jobs:
        app.queue.add_job(job)
    app.transcription_worker()
    assert attempts == [False, True, False, True]
    assert settings.device == 'auto'
    for job in jobs:
        assert job.status == m.JobStatus.FINISHED
        transcript = Path(job.transcript_file).read_text(encoding='utf-8')
        assert 'CPU replacement' in transcript
        assert 'GPU partial' not in transcript


@pytest.mark.parametrize('combined', [False, True])
def test_remote_cpu_retry_replaces_partial_document(app, tmp_path, monkeypatch, combined):
    monkeypatch.setattr(m, 'remote_audio_suffix', lambda *args: '.flac')
    monkeypatch.setattr(app.inference_backend, 'supports_workflow', lambda *args: combined)
    monkeypatch.setattr(app.inference_backend, 'get_model', lambda ref: SimpleNamespace(engine='pyannote'))

    def workflow(request, **callbacks):
        callbacks['on_transcription_segment'](_segment(' GPU partial'))
        callbacks['on_event']({'type': 'task_started', 'operation': 'transcription', 'retry': True})
        callbacks['on_transcription_segment'](_segment(' CPU replacement'))
        return InferenceWorkflowResult(transcription_info=TranscriptionInfo(duration=3))

    def transcribe(request, **callbacks):
        callbacks['on_segment'](_segment(' GPU partial'))
        callbacks['on_reset']()
        callbacks['on_segment'](_segment(' CPU replacement'))
        return TranscriptionInfo(duration=3)

    monkeypatch.setattr(app.inference_backend, 'run_workflow', workflow)
    monkeypatch.setattr(app.inference_backend, 'transcribe', transcribe)
    job = _job(tmp_path, detection='auto' if combined else 'none')
    job.transcription_model = ModelRef('test-server', 'whisper')
    job.diarization_model = ModelRef('test-server', 'pyannote')
    app.queue.add_job(job)
    app.transcription_worker()
    assert job.status == m.JobStatus.FINISHED, job.error_message
    transcript = Path(job.transcript_file).read_text(encoding='utf-8')
    assert 'CPU replacement' in transcript
    assert 'GPU partial' not in transcript


@pytest.mark.parametrize("overlapping", [True, False])
@pytest.mark.parametrize("remote", [False, True])
def test_nemotron_workflow_uses_detected_language_for_passages(app, tmp_path, monkeypatch, overlapping, remote):
    monkeypatch.setattr(m, 'remote_audio_suffix', lambda *args: '.flac' if remote else None)
    progress = []
    monkeypatch.setattr(app, 'set_progress', lambda step, value, *_: progress.append((step, value)))
    diarization = DiarizationResult((
        DiarizationSegment(0, 3000, 'SPEAKER_00'),
        DiarizationSegment(1100, 1530, 'SPEAKER_01'),
    ))
    words = (
        TranscriptionWord(' Am', 0.1, 0.2),
        TranscriptionWord(' 30.', 0.2, 0.35),
        TranscriptionWord(' November', 0.35, 0.55),
        TranscriptionWord(' treffen', 0.55, 0.7),
        TranscriptionWord(' wir', 0.7, 0.8),
        TranscriptionWord(' uns.', 0.8, 0.9),
        TranscriptionWord(' Ja.', 1.1, 1.53),
        TranscriptionWord(' Weiter.', 1.8, 2.5),
    )
    segment = TranscriptionSegment(0.1, 2.5, ' Am 30. November treffen wir uns. Ja. Weiter.', words)

    def run_workflow(request, **callbacks):
        assert request.diarization.num_speakers is None
        assert request.transcription.language is None
        callbacks['on_event']({'type': 'log', 'operation': 'diarization', 'msg': 'Using cuda'})
        callbacks['on_event']({
            'type': 'progress', 'operation': 'diarization', 'step': 'diarization', 'pct': 60,
        })
        callbacks['on_diarization_result'](diarization)
        callbacks['on_event']({
            'type': 'status', 'operation': 'transcription', 'message_id': 'language_detect',
            'params': {'lang': 'de', 'prob': '1.00'},
        })
        callbacks['on_transcription_segment'](segment)
        return InferenceWorkflowResult(transcription_info=TranscriptionInfo(duration=3))

    def diarize(request, **callbacks):
        callbacks['on_progress']('diarization', 60)
        return diarization

    def transcribe(request, **callbacks):
        assert request.language is None
        callbacks['on_status']('language_detect', {'lang': 'de', 'prob': '1.00'}, 'info')
        callbacks['on_segment'](segment)
        return TranscriptionInfo(duration=3)

    job = _job(tmp_path, detection='2')
    if remote:
        monkeypatch.setattr(app.inference_backend, 'supports_workflow', lambda *args: True)
        monkeypatch.setattr(app.inference_backend, 'get_model', lambda ref: SimpleNamespace(engine='nemotron'))
        monkeypatch.setattr(app.inference_backend, 'run_workflow', run_workflow)
        job.transcription_model = ModelRef('test-server', 'whisper')
        job.diarization_model = ModelRef('test-server', 'local-nemotron/default')
    else:
        monkeypatch.delattr(app, '_run_diarize_subprocess')
        monkeypatch.setattr(app.inference_backend, 'diarize', diarize)
        monkeypatch.setattr(app.inference_backend, 'transcribe', transcribe)
    job.overlapping = overlapping
    job.timestamps = False
    app.queue.add_job(job)
    app.transcription_worker()

    assert job.status == m.JobStatus.FINISHED, job.error_message
    assert (2, 60) in progress
    if remote:
        assert 'Nemotron: Using cuda' in app.logs
    transcript = Path(job.transcript_file).read_text(encoding='utf-8')
    assert 'S00: Am 30. November treffen wir uns.</a>' in transcript
    assert transcript.count(' Ja.</a>') == 1
    assert ('//S01: Ja.' in transcript) is overlapping
    assert 'S01: Ja.' in transcript
    assert 'Weiter.' in transcript


def test_default_diarization_does_not_select_pyannote_on_an_older_server(app, monkeypatch):
    pyannote = ModelRef('test-server', 'local-pyannote/default')
    whisper = ModelRef('test-server', 'local-crispasr/precise')
    monkeypatch.setattr(app.inference_backend, 'list_models',
                        lambda capability: [SimpleNamespace(ref=pyannote, engine='pyannote')])
    assert m.select_diarization_model(app.inference_backend, whisper) == ModelRef('local-nemotron', 'default')
    monkeypatch.setitem(m.config, 'diarization_engine', 'pyannote')
    assert m.select_diarization_model(app.inference_backend, whisper) == pyannote
