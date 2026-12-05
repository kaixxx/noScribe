"""Publish a diarization worker's overall progress."""

import threading


# Repeat the last value during long operations such as model loading to keep
# the server stream alive through a reverse proxy's idle timeout.
KEEPALIVE_S = 15


class DiarizationProgress:
    def __init__(self, queue):
        self.queue = queue
        self.percent = 0
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._repeat, daemon=True)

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

    def _repeat(self):
        while not self.stop.wait(KEEPALIVE_S):
            with self.lock:
                self._send()

    def __enter__(self):
        self._send()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
