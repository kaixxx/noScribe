"""Publish a diarization worker's overall progress."""

import threading


class DiarizationProgress:
    def __init__(self, queue):
        self.queue = queue
        self.percent = 0
        self.lock = threading.Lock()

    def __call__(self, percent):
        percent = min(100, int(percent))
        with self.lock:
            if percent > self.percent:
                self.percent = percent
                self._send()

    def _send(self):
        try:
            self.queue.put({"type": "progress", "step": "diarization", "pct": self.percent})
        except Exception:
            pass

    def __enter__(self):
        self._send()
        return self

    def __exit__(self, *exc):
        pass
