"""Ordered GUI tasks with bounded batching of ordinary log text."""

from collections import deque
from queue import Empty
from threading import Lock


LOG_BATCH_CHARS = 2048


class LogAppend:
    """A plain log append that can be joined with an adjacent plain append."""

    def __init__(self, append, text, where):
        self.append = append
        self.parts = [text]
        self.length = len(text)
        self.where = where

    def merge(self, other):
        if (self.append != other.append or self.where != other.where
                or self.length + other.length > LOG_BATCH_CHARS):
            return False
        self.parts.extend(other.parts)
        self.length += other.length
        return True

    def __call__(self):
        self.append("".join(self.parts), [], "", "", self.where)


class UiTaskQueue:
    """Merge adjacent plain log writes while preserving other task ordering."""

    def __init__(self):
        self._tasks = deque()
        self._lock = Lock()

    def put(self, task):
        with self._lock:
            if (isinstance(task, LogAppend) and self._tasks
                    and isinstance(self._tasks[-1], LogAppend)
                    and self._tasks[-1].merge(task)):
                return
            self._tasks.append(task)

    def get_nowait(self):
        with self._lock:
            if not self._tasks:
                raise Empty
            return self._tasks.popleft()

    def empty(self):
        with self._lock:
            return not self._tasks
