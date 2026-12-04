from queue import SimpleQueue

from noScribe.plugins.diarization_progress import DiarizationProgress
from noScribe.plugins.local_pyannote.worker import _report_progress


def test_pyannote_worker_progress_combines_phases_into_one_scale():
    queue = SimpleQueue()
    with DiarizationProgress(queue) as progress:
        _report_progress(progress, "segmentation", None, total=4, completed=2)
        _report_progress(progress, "segmentation", None)
        _report_progress(progress, "embeddings", None, total=4, completed=2)
        _report_progress(progress, "segmentation", None, total=4, completed=1)
        _report_progress(progress, "embeddings", None, total=4, completed=4)
        _report_progress(progress, "clustering", None)
        progress(100)

    events = []
    while not queue.empty():
        events.append(queue.get())
    assert events == [
        {"type": "progress", "step": "diarization", "pct": percent}
        for percent in (0, 15, 30, 65, 99, 100)
    ]
