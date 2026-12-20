"""Interruptible parent-side reads, including when a native child dies mid-message."""
import logging
import queue
import threading


class WorkerSender:
    def __init__(self, connection, lock):
        self.connection = connection
        self.lock = lock

    def put(self, value):
        with self.lock:
            self.connection.send(value)


class WorkerChannel:
    def __init__(self, connection, sender_lock):
        self.connection = connection
        # Keep the spawn-context semaphore alive until the child has exited.
        self.sender_lock = sender_lock
        self.messages = queue.Queue(maxsize=32)
        self.stopped = threading.Event()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            while not self.stopped.is_set():
                value = self.connection.recv()
                while not self.stopped.is_set():
                    try:
                        self.messages.put(value, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except (EOFError, OSError):
            pass
        finally:
            self.connection.close()

    def get(self, timeout):
        try:
            return self.messages.get(timeout=timeout)
        except queue.Empty:
            if not self.reader.is_alive() and self.messages.empty():
                raise EOFError("Worker channel closed")
            raise

    def close(self):
        self.stopped.set()

    def join_thread(self):
        # The child has been stopped and the parent owns no sending handle.
        self.reader.join(timeout=1)


def start_worker(context, entrypoint, args):
    reader, writer = context.Pipe(duplex=False)
    sender_lock = context.Lock()
    process = context.Process(target=entrypoint, args=(args, WorkerSender(writer, sender_lock)))
    try:
        process.start()
    except BaseException:
        reader.close()
        raise
    finally:
        writer.close()
    return process, WorkerChannel(reader, sender_lock)


def stop_worker(process, channel):
    """Wait briefly for normal exit, then terminate and escalate to kill."""
    try:
        process.join(timeout=0.2)
        if process.is_alive():
            try:
                process.terminate()
            except OSError:
                logging.getLogger(__name__).exception("Worker termination failed")
            process.join(timeout=2)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        if process.is_alive():
            raise RuntimeError("Inference subprocess survived a hard kill")
        process.close()
    finally:
        channel.close()
        channel.join_thread()
