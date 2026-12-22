import io
import threading

import pytest

pytest.importorskip("tkinter")

from noScribe import main
from noScribe.inference import InferenceWorkerError
from noScribe.jobs import JobStatus, TranscriptionJob, TranscriptionQueue
from noScribe.main import App, _gui_error_message


def _app_stub():
    app = object.__new__(App)
    app._headless = False
    app._shutting_down = False
    app._ui_thread_id = threading.get_ident()
    app._ui_tasks = main.UiTaskQueue()
    app._queued_progress = -1
    app.cancel = False
    app.after = lambda delay, callback: None
    app.after_cancel = lambda timer: None
    return app


def test_background_ui_work_is_queued_for_main_thread():
    app = _app_stub()
    called_on = []

    worker = threading.Thread(
        target=lambda: app._dispatch_ui(
            lambda: called_on.append(threading.get_ident())
        )
    )
    worker.start()
    worker.join()

    assert called_on == []
    app._ui_tasks.get_nowait()()
    assert called_on == [app._ui_thread_id]


def test_main_thread_ui_work_runs_immediately():
    app = _app_stub()
    called_on = []

    app._dispatch_ui(lambda: called_on.append(threading.get_ident()))

    assert called_on == [app._ui_thread_id]
    assert app._ui_tasks.empty()


def test_drain_yields_even_with_continuously_queued_work():
    app = _app_stub()
    scheduled = []
    app.after = lambda delay, callback: scheduled.append((delay, callback))
    handled = []

    def task():
        handled.append(1)
        if len(handled) < 100:
            app._ui_tasks.put(task)

    app._ui_tasks.put(task)
    app._drain_ui_tasks()
    assert 0 < len(handled) <= 32
    assert not app._ui_tasks.empty()
    assert scheduled == [(5, app._drain_ui_tasks)]
    while not app._ui_tasks.empty():
        app._drain_ui_tasks()
    assert len(handled) == 100
    assert scheduled[-1] == (20, app._drain_ui_tasks)


def test_redundant_progress_is_filtered_before_gui_dispatch():
    app = _app_stub()
    applied = []
    app._apply_progress = applied.append

    def produce():
        for value in (10, 10.1, 10.2, 20, 20.1):
            for _ in range(100):
                app.set_progress(3, value)
        app.set_progress(0, 0)

    worker = threading.Thread(target=produce)
    worker.start()
    worker.join()
    assert not applied
    while not app._ui_tasks.empty():
        app._ui_tasks.get_nowait()()
    assert applied == pytest.approx([0.145, 0.24, -1])


def test_log_stop_button_can_cancel_audio_conversion_before_progress():
    class Button:
        state = None

        def configure(self, state=None, **_kwargs):
            if state is not None:
                self.state = state

    app = _app_stub()
    app.queue = TranscriptionQueue()
    app.queue_run_btn = Button()
    app.queue_stop_btn = Button()
    app.queue_clear_btn = Button()
    app.log_stop_btn = Button()
    app.update_queue_table = app.update_queue_controls
    app.update_queue_controls()
    assert app.log_stop_btn.state == app.queue_stop_btn.state == main.ctk.DISABLED

    job = TranscriptionJob()
    app.queue.add_job(job)
    job.set_running()
    worker = threading.Thread(target=app.update_queue_controls)
    worker.start()
    worker.join()
    assert app.log_stop_btn.state == main.ctk.DISABLED

    app._ui_tasks.get_nowait()()
    assert app.log_stop_btn.state == app.queue_stop_btn.state == main.ctk.NORMAL
    assert app.on_queue_stop(ask_before_canceling=False)
    assert app.cancel and job.status == JobStatus.CANCELING

    job.set_canceled()
    app.update_queue_controls()
    assert app.log_stop_btn.state == app.queue_stop_btn.state == main.ctk.DISABLED


def test_background_progress_messages_replace_one_line_atomically():
    class FakeTextbox:
        def __init__(self):
            self.text = "embeddings: 50%"

        def winfo_exists(self):
            return True

        def configure(self, **_values):
            pass

        def get(self, _start, _end):
            return self.text

        def delete(self, _start, _end):
            self.text = ""

        def insert(self, _position, text, _tags):
            self.text += text

        def yview_moveto(self, _position):
            pass

    app = _app_stub()
    app.log_textbox = FakeTextbox()
    app.log_len = len(app.log_textbox.text)
    app._screen_log_line_live = True
    app.log_file = None

    worker = threading.Thread(target=lambda: (
        app.logr("embeddings: 75%", where="screen"),
        app.logr("embeddings: 100%", where="screen"),
    ))
    worker.start()
    worker.join()

    # Tk must not be read or written by the worker thread.
    assert app.log_textbox.text == "embeddings: 50%"
    while not app._ui_tasks.empty():
        app._ui_tasks.get_nowait()()

    assert app.log_textbox.text == "embeddings: 100%"
    assert app.log_len == len(app.log_textbox.text)


def test_gui_error_uses_short_message_from_wrapped_backend_error(monkeypatch):
    monkeypatch.setattr(
        main,
        "t",
        lambda message_id, **params: f"{message_id}: {params['name']}",
    )
    technical = InferenceWorkerError(
        "HTTPConnectionPool(host='server'): Max retries exceeded",
        user_message_id="err_remote_backend_connection",
        user_message_params={"name": "IfS-Server"},
    )
    try:
        raise RuntimeError("step failed") from technical
    except RuntimeError as wrapped:
        message = _gui_error_message(wrapped)

    assert "IfS-Server" in message
    assert "HTTPConnectionPool" not in message


def test_error_logged_from_worker_shows_no_file_prefix_on_screen():
    """The screen part of App.log runs later on the UI thread when called from
    the transcription thread. It used to see the text the file part had
    already rewritten, so an error logged during a job -- "Transcription
    failed: ...", or the warning that there are more speakers than names --
    showed the log file's "ERROR: " prefix in the window."""
    app = _app_stub()
    app.log_file = io.StringIO()
    shown = []
    app._append_log_text = lambda txt, tags, link, tb, where: shown.append(txt)

    worker = threading.Thread(target=lambda: app.log("boom\n", tags="error"))
    worker.start()
    worker.join()
    app._ui_tasks.get_nowait()()

    assert shown == ["boom\n"]
    assert app.log_file.getvalue().startswith("ERROR: boom")


class _FakeLogTextbox:
    """Just enough of the log textbox for App.log and App.logr."""

    def __init__(self):
        self.text = ""
        self.insertions = 0
        self.view = (0.0, 1.0)

    def winfo_exists(self):
        return True

    def configure(self, **kwargs):
        pass

    def get(self, start, end):
        assert (start, end) == ("end-1c linestart", "end-1c")
        return self.text.rsplit("\n", 1)[-1]

    def delete(self, start, end):
        if (start, end) == ("end-3c", "end-1c"):
            self.text = self.text[:-2]
        else:
            self.text = self.text[: len(self.text) - len(self.get(start, end))]

    def insert(self, index, txt, tags=None):
        self.text += txt
        self.insertions += 1

    def yview_moveto(self, fraction):
        height = self.view[1] - self.view[0]
        first = min(fraction, 1.0 - height)
        self.view = (first, first + height)

    def yview(self):
        return self.view

    def see(self, index):
        assert index == main.tk.END
        self.yview_moveto(1)


def test_progress_lines_from_worker_replace_each_other():
    """logr replaces the last line of the log, e.g. with the next progress
    step of speaker identification. It deleted that line at once, on the
    worker thread, while the inserts before it still waited for the UI
    thread -- so progress lines that came faster than the queue is drained
    ran together on one line."""
    app = _app_stub()
    app.log_file = None
    app.log_len = 0
    app.log_textbox = _FakeLogTextbox()

    def worker():
        app.logn("Speaker identification")
        app.logr("segmentation: 10%")
        app.logr("segmentation: 20%")

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    while not app._ui_tasks.empty():
        app._ui_tasks.get_nowait()()

    assert app.log_textbox.text == "Speaker identification\nsegmentation: 20%"


def test_transcript_bursts_batch_screen_writes_without_losing_log_order(capsys):
    app = _app_stub()
    app.log_file = io.StringIO()
    app.log_len = 0
    app.log_textbox = _FakeLogTextbox()

    def produce():
        for _ in range(100):
            app.log("Ja, ", where="screen")
        app.logn("warning", tags="error")
        app.logr("processing", where="screen")
        for _ in range(100):
            app.log("Nein, ", where="screen")

    worker = threading.Thread(target=produce)
    worker.start()
    worker.join()
    assert app.log_textbox.text == ""
    while not app._ui_tasks.empty():
        app._ui_tasks.get_nowait()()
    assert app.log_textbox.text == "Ja, " * 100 + "warning\nprocessing\n" + "Nein, " * 100
    assert app.log_textbox.insertions < 10
    assert app.log_file.getvalue() == "ERROR: warning\n"
    console = capsys.readouterr().out
    assert console.count("Ja, ") == 100
    assert console.count("Nein, ") == 100


def test_log_batches_have_a_size_limit():
    tasks = main.UiTaskQueue()
    for _ in range(500):
        tasks.put(main.LogAppend(str, "x" * 100, "screen"))
    sizes = []
    while not tasks.empty():
        sizes.append(tasks.get_nowait().length)
    assert max(sizes) <= 2048
    assert sum(sizes) == 50000


def test_log_message_after_live_progress_starts_a_new_line(capsys):
    app = _app_stub()
    app.log_file = io.StringIO()
    app.log_len = 0
    app.log_textbox = _FakeLogTextbox()

    app.logr("diarization: 0%")
    app.logn("Nemotron: Using cpu")
    app.logr("diarization: 20%")
    app.logr("diarization: 100%")
    app.logn()

    assert app.log_textbox.text == "diarization: 0%\nNemotron: Using cpu\ndiarization: 100%\n"
    assert app.log_len == len(app.log_textbox.text)
    assert app.log_file.getvalue().splitlines() == [
        "diarization: 0%", "Nemotron: Using cpu", "diarization: 20%", "diarization: 100%", "",
    ]
    assert "diarization: 0%\nNemotron: Using cpu\n" in capsys.readouterr().out


@pytest.mark.parametrize("combined", [False, True])
def test_transcription_diagnostics_are_only_written_to_file(combined, capsys):
    from types import SimpleNamespace

    app = _app_stub()
    app.log_file = io.StringIO()
    app.log_len = 0
    app.log_textbox = _FakeLogTextbox()
    app.cancel = False
    job = TranscriptionJob()
    job.status = JobStatus.TRANSCRIPTION
    messages = [
        ("debug", "Available RAM: 8094 MiB"),
        ("debug", "CrispASR: decoding audio 3533.00–3600.01 s"),
        ("warn", "CrispASR CUDA access violation at 1636.31 s. Resuming in a fresh process."),
        ("warn", "Other worker warning."),
    ]

    def transcribe(_request, **callbacks):
        for level, message in messages:
            callbacks["on_log"](level, message)

    def run_workflow(_request, **callbacks):
        for level, message in messages:
            callbacks["on_event"]({
                "type": "log", "operation": "transcription",
                "level": level, "msg": message,
            })

    app.inference_backend = SimpleNamespace(transcribe=transcribe, run_workflow=run_workflow)
    if combined:
        from noScribe.models import ModelRef
        job.transcription_model = ModelRef("server", "precise")
        job.diarization_model = ModelRef("server", "nemotron")
        app.inference_backend.get_model = lambda _ref: SimpleNamespace(engine="nemotron")
        app._run_remote_workflow("audio.wav", job, on_segment=lambda *_: None, diarization=[])
    else:
        app._run_whisper_subprocess_stream("audio.wav", job, on_segment=lambda *_: None)
    assert app.log_file.getvalue().splitlines() == [message for _, message in messages]
    assert app.log_textbox.text == "Other worker warning.\n"
    assert capsys.readouterr().out == "Other worker warning.\n"


def _spinner_app(monkeypatch):
    app = _app_stub()
    app.log_file = io.StringIO()
    app.log_len = 0
    app.log_textbox = _FakeLogTextbox()
    now = [0.0]
    monkeypatch.setattr(main.time, "monotonic", lambda: now[0])
    return app, now


def test_spinner_rotates_in_place_and_never_enters_log_output(monkeypatch, capsys):
    app, now = _spinner_app(monkeypatch)
    app.log("Recognized text.")
    app._set_log_spinner(True)
    now[0] = 0.3
    app._tick_log_spinner()
    assert app.log_textbox.text == "Recognized text."
    for frame in "-\\|/":
        now[0] += 0.3
        app._tick_log_spinner()
        assert app.log_textbox.text == "Recognized text. " + frame
        assert app.log_len == len("Recognized text.")
    app._set_log_spinner(False)
    assert app.log_textbox.text == "Recognized text."
    assert app.log_file.getvalue() == "Recognized text."
    assert capsys.readouterr().out == "Recognized text."


@pytest.mark.parametrize("view", [(0.8, 1.0), (0.3, 0.5)])
def test_spinner_preserves_bottom_or_manually_scrolled_view(monkeypatch, view):
    app, now = _spinner_app(monkeypatch)
    app.log("Recognized text.")
    app.log_textbox.view = view
    original_insert = app.log_textbox.insert
    original_delete = app.log_textbox.delete

    def shift_view(edit, *args):
        edit(*args)
        first, last = app.log_textbox.view
        app.log_textbox.view = (first - 0.01, last - 0.01)

    app.log_textbox.insert = lambda *args: shift_view(original_insert, *args)
    app.log_textbox.delete = lambda *args: shift_view(original_delete, *args)
    app._set_log_spinner(True)
    for frame in range(40):
        now[0] = 1.0 + frame
        app._tick_log_spinner()
        assert app.log_textbox.view == pytest.approx(view)
    app._set_log_spinner(False)
    assert app.log_textbox.view == pytest.approx(view)
    assert app.log_textbox.text == "Recognized text."


def test_new_text_removes_spinner_and_delays_its_return(monkeypatch):
    app, now = _spinner_app(monkeypatch)
    app.log("First sentence.")
    app._set_log_spinner(True)
    now[0] = 1.0
    app._tick_log_spinner()
    app.log(" Next sentence.")
    assert app.log_textbox.text == "First sentence. Next sentence."
    now[0] = 1.2
    app._tick_log_spinner()
    assert not app._log_spinner_visible
    now[0] = 2.0
    app._tick_log_spinner()
    assert app._log_spinner_visible
    app.logr("Processing status", where="screen")
    assert app.log_textbox.text == "First sentence. Next sentence.\nProcessing status"
    assert app.log_len == len(app.log_textbox.text)
    app._set_log_spinner(False)


@pytest.mark.parametrize("reason", ["cancel", "_shutting_down"])
def test_spinner_stops_and_cancels_pending_timer(monkeypatch, reason):
    app, now = _spinner_app(monkeypatch)
    scheduled, cancelled = [], []
    app.after = lambda delay, callback: scheduled.append(delay) or len(scheduled)
    app.after_cancel = cancelled.append
    app._set_log_spinner(True)
    now[0] = 1.0
    app._tick_log_spinner()
    assert app._log_spinner_visible
    setattr(app, reason, True)
    app._tick_log_spinner()
    assert not app._log_spinner_active
    assert not app._log_spinner_visible
    assert app.log_textbox.text == ""
    assert len(scheduled) == 2
    setattr(app, reason, False)
    app._set_log_spinner(True)
    app._set_log_spinner(False)
    assert cancelled == [3]


def test_spinner_requests_from_worker_only_touch_widgets_on_gui_thread(monkeypatch):
    app, now = _spinner_app(monkeypatch)
    worker = threading.Thread(target=lambda: app._set_log_spinner(True))
    worker.start()
    worker.join()
    assert not app.__dict__.get('_log_spinner_active', False)
    app._ui_tasks.get_nowait()()
    assert app._log_spinner_active
    now[0] = 1.0
    app._tick_log_spinner()
    worker = threading.Thread(target=lambda: app._set_log_spinner(False))
    worker.start()
    worker.join()
    assert app._log_spinner_visible
    app._ui_tasks.get_nowait()()
    assert app.log_textbox.text == ""


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_transcription_stops_spinner_after_success_or_error(monkeypatch, combined, fails):
    from types import SimpleNamespace
    from noScribe.models import ModelRef

    app, now = _spinner_app(monkeypatch)
    job = TranscriptionJob()
    job.status = JobStatus.TRANSCRIPTION
    app.update_queue_table = lambda: None

    def run(_request, **callbacks):
        if combined:
            callbacks["on_event"]({"type": "task_started", "operation": "transcription"})
        assert app._log_spinner_active
        now[0] = 1.0
        app._tick_log_spinner()
        assert app._log_spinner_visible
        if fails:
            raise RuntimeError("failed job")

    app.inference_backend = SimpleNamespace(transcribe=run, run_workflow=run,
                                           get_model=lambda ref: SimpleNamespace(engine="nemotron"))
    job.transcription_model = ModelRef("server", "precise")
    job.diarization_model = ModelRef("server", "nemotron")

    def transcribe():
        if combined:
            app._run_remote_workflow("audio.wav", job, on_segment=lambda *_: None, diarization=[])
        else:
            app._run_whisper_subprocess_stream("audio.wav", job, on_segment=lambda *_: None)

    if fails:
        with pytest.raises(RuntimeError, match="failed job"):
            transcribe()
    else:
        transcribe()
    assert not app._log_spinner_active
    assert not app._log_spinner_visible
