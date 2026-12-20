import io
import queue
import threading
from unittest.mock import Mock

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
    app._ui_tasks = queue.Queue()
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


@pytest.mark.parametrize(
    ('speaker_detection', 'steps', 'expected'),
    [
        (
            'none',
            [(1, 0), (1, 100), (3, 0), (3, 50), (3, 99.9)],
            [
                "Overall progress: 0% (1/2) | audio conversion",
                "Overall progress: 5% (1/2) | audio conversion",
                "Overall progress: 5% (2/2) | transcription",
                "Overall progress: 52% (2/2) | transcription",
                "Overall progress: 99% (2/2) | transcription",
            ],
        ),
        (
            'enabled',
            [(1, 0), (1, 100), (2, 0), (2, 100), (3, 0), (3, 100)],
            [
                "Overall progress: 0% (1/3) | audio conversion",
                "Overall progress: 5% (1/3) | audio conversion",
                "Overall progress: 5% (2/3) | speaker identification",
                "Overall progress: 50% (2/3) | speaker identification",
                "Overall progress: 50% (3/3) | transcription",
                "Overall progress: 99% (3/3) | transcription",
            ],
        ),
    ],
)
def test_progress_label_follows_stage_boundaries(monkeypatch, speaker_detection, steps, expected):
    labels = {
        'overall_progress': 'Overall progress: ',
        'audio_conversion': 'audio conversion',
        'speaker_identification': 'speaker identification',
        'transcription': 'transcription',
    }
    monkeypatch.setattr(main, 't', labels.__getitem__)
    app = _app_stub()
    app.current_progress = -1
    app.current_progress_step = 0
    app.log_progress_bar = Mock()
    app.log_progress_group = Mock()
    app.log_progress_group.winfo_manager.return_value = ''
    app.log_progress_label = Mock()
    app.queue_row_widgets = {}
    app.queue = TranscriptionQueue()
    job = TranscriptionJob()
    app.queue.add_job(job)
    job.set_running()

    for stage_value in steps:
        app.set_progress(*stage_value, speaker_detection)
    assert [call.kwargs['text'] for call in app.log_progress_label.configure.call_args_list] == expected
    app.log_progress_group.pack.assert_called()
    assert 0.99 <= job.progress < 1

    app.log_progress_group.winfo_manager.return_value = 'pack'
    app.set_progress(0, 0)
    app.log_progress_group.pack_forget.assert_called_once()
    app.log_progress_bar.set.assert_called_with(0)
    app.log_progress_label.configure.assert_called_with(text='')

    app.set_progress(1, 0, speaker_detection)
    app.log_progress_label.configure.assert_called_with(text=expected[0])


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

    def winfo_exists(self):
        return True

    def configure(self, **kwargs):
        pass

    def get(self, start, end):
        assert (start, end) == ("end-1c linestart", "end-1c")
        return self.text.rsplit("\n", 1)[-1]

    def delete(self, start, end):
        self.text = self.text[: len(self.text) - len(self.get(start, end))]

    def insert(self, index, txt, tags=None):
        self.text += txt

    def yview_moveto(self, fraction):
        pass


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
