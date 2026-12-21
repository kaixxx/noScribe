"""FastAPI transport for queued, zero-retention inference workflows."""

from __future__ import annotations

import json
import asyncio
import logging
import math
import re
import os
import queue
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Iterator, Mapping, Protocol

from fastapi import FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..http_api_protocol import (
    AUDIO_UPLOAD_CONTENT_TYPES,
    NOSCRIBE_HTTP_API_PROTOCOL_VERSION,
    OPUS_UPLOAD_FEATURE,
)
from ..worker_errors import WorkerError, WorkerRetryError
from . import audit
from .config import ServerConfig
from .jobs import (
    InvalidJobState,
    JobNotFound,
    JobScheduler,
    JobSnapshot,
    JobState,
    JobTask,
    QueueFull,
)
from .openai_audio import InvalidTranscriptionAudio
from .openai_transcription import install_openai_transcription
from .storage import prepare_runtime_directory


MAX_RESERVATION_JSON_BYTES = 64 * 1024
logger = logging.getLogger("uvicorn.error")
_END = object()
_AUDIO_SUFFIX_BY_CONTENT_TYPE = {
    **{mime: suffix for suffix, mime in AUDIO_UPLOAD_CONTENT_TYPES.items()},
    "audio/x-flac": ".flac",
    "audio/opus": ".opus",
    "application/ogg": ".opus",
}
_BINARY_CONTENT_TYPE = "application/octet-stream"


def _audio_content_type(request: Request) -> str:
    return request.headers.get("content-type", "").partition(";")[0].strip().lower()


def _failure_details(error: Exception) -> dict:
    """Report worker metadata without copying exception messages or tracebacks."""
    if isinstance(error, WorkerRetryError):
        error = error.cpu_error
    if not isinstance(error, WorkerError):
        return {"exception_type": type(error).__name__}
    fields = ("exception_type", "stage", "device", "classification", "exitcode")
    return {
        field: getattr(error, field)
        for field in fields
        if getattr(error, field) is not None
    }


class WorkflowProcessor(Protocol):
    def list_models(self) -> list[Mapping[str, object]]: ...

    def validate_tasks(self, tasks: tuple[JobTask, ...]) -> None: ...

    def process(
        self,
        job: JobSnapshot,
        audio_path: Path,
        emit: Callable[[dict], None],
        is_cancelled: Callable[[], bool],
    ) -> None: ...

    def cancel(self) -> None: ...


class TaskBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: str = Field(min_length=1, max_length=32)
    model: str = Field(min_length=1, max_length=256)
    options: dict[str, object] = Field(default_factory=dict)


class AudioBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str = Field(min_length=1, max_length=512)
    size: int = Field(gt=0)


class JobBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tasks: list[TaskBody] = Field(min_length=1, max_length=2)
    audio: AudioBody


class InferenceService:
    def __init__(
        self,
        config: ServerConfig,
        scheduler: JobScheduler,
        processor: WorkflowProcessor,
    ):
        self.config = config
        self.scheduler = scheduler
        self.processor = processor
        self._cancel_events: dict[str, threading.Event] = {}
        self._client_activity: dict[str, float] = {}
        self._lock = threading.Lock()
        prepare_runtime_directory(
            self.config.runtime_dir, require_tmpfs=self.config.require_tmpfs
        )

    async def receive_audio(
        self,
        request: Request,
        snapshot: JobSnapshot,
        token: str,
    ) -> Path:
        suffix = Path(snapshot.audio_filename).suffix.casefold()
        content_type = _audio_content_type(request)
        if (
            content_type != _BINARY_CONTENT_TYPE
            and _AUDIO_SUFFIX_BY_CONTENT_TYPE.get(content_type) != suffix
        ):
            raise HTTPException(415, "Content-Type must match the reserved FLAC or Opus audio.")
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                declared_length = int(content_length)
            except ValueError as error:
                raise HTTPException(400, "Invalid Content-Length header.") from error
            if declared_length != snapshot.audio_size:
                raise HTTPException(400, "Upload size differs from the reservation.")

        self.scheduler.begin_upload(snapshot.job_id, token)
        try:
            descriptor, filename = tempfile.mkstemp(
                prefix="upload-", suffix=suffix, dir=self.config.runtime_dir
            )
        except OSError as error:
            # begin_upload owns the sole processing slot.  Release it even if
            # the runtime filesystem is full or otherwise unavailable.
            audit.write("upload_failed", job_id=snapshot.job_id, user_id=snapshot.user_id,
                        **audit.failure(error))
            self.scheduler.cancel(snapshot.job_id, token)
            self.scheduler.finish_cancel(snapshot.job_id, token)
            raise HTTPException(
                507, "Could not create temporary upload storage."
            ) from error
        path = Path(filename)
        received = 0
        started = time.monotonic()
        try:
            with os.fdopen(descriptor, "wb") as stream:
                chunks = request.stream().__aiter__()
                while True:
                    remaining = (
                        self.config.upload_timeout_seconds
                        - (time.monotonic() - started)
                    )
                    if remaining <= 0:
                        raise HTTPException(408, "Audio upload timed out.")
                    try:
                        chunk = await asyncio.wait_for(
                            anext(chunks), timeout=min(remaining, self.config.client_idle_timeout_seconds)
                        )
                    except StopAsyncIteration:
                        break
                    except TimeoutError as error:
                        raise HTTPException(408, "Audio upload stopped responding.") from error
                    if self.scheduler.get(snapshot.job_id, token, renew=False).state is JobState.CANCELING:
                        raise HTTPException(409, "Audio upload was cancelled.")
                    received += len(chunk)
                    if received > self.config.max_upload_bytes:
                        raise HTTPException(413, "Audio upload is too large.")
                    if received > snapshot.audio_size:
                        raise HTTPException(400, "Upload exceeds its reserved size.")
                    stream.write(chunk)
            if received != snapshot.audio_size:
                raise HTTPException(400, "Upload size differs from the reservation.")
            audit.write('upload_completed', job_id=snapshot.job_id, user_id=snapshot.user_id,
                        audio_bytes=received, elapsed_seconds=round(time.monotonic() - started, 3))
            return path
        except BaseException as error:
            audit.write("upload_failed", job_id=snapshot.job_id, user_id=snapshot.user_id,
                        **audit.failure(error))
            path.unlink(missing_ok=True)
            self.scheduler.cancel(snapshot.job_id, token)
            self.scheduler.finish_cancel(snapshot.job_id, token)
            raise

    def stream_processing(
        self, snapshot: JobSnapshot, token: str, audio_path: Path, *, client_lease=False
    ) -> StreamingResponse:
        events = self.processing_events(snapshot, token, audio_path, heartbeat=True,
                                        client_lease=client_lease)

        async def encode():
            completed = False
            try:
                while True:
                    event = await asyncio.to_thread(next, events, _END)
                    if event is _END:
                        completed = True
                        return
                    yield "\n" if event is None else json.dumps(event, ensure_ascii=False) + "\n"
            finally:
                if not completed:
                    try:
                        self.cancel(snapshot.job_id, token)
                    except JobNotFound:
                        pass

        return StreamingResponse(
            encode(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    def processing_events(
        self, snapshot: JobSnapshot, token: str, audio_path: Path, *,
        heartbeat=False, client_lease=False,
    ) -> Iterator[dict]:
        events: queue.Queue[object] = queue.Queue(maxsize=100)
        cancel_event = threading.Event()
        timed_out = threading.Event()
        finished = threading.Event()
        watchdog_stop = threading.Event()
        client_timeout = threading.Event()
        processing_started = time.monotonic()
        task_started = {}
        with self._lock:
            if self.scheduler.get(snapshot.job_id, token, renew=False).state is JobState.CANCELING:
                cancel_event.set()
            self._cancel_events[snapshot.job_id] = cancel_event
            if client_lease:
                self._client_activity[snapshot.job_id] = time.monotonic()

        def emit(event: dict) -> None:
            kind = event.get("type")
            details = {}
            if kind in {"task_started", "task_result"}:
                details["operation"] = event.get("operation")
                details["task_index"] = event.get("task_index")
                task_key = (event.get("operation"), event.get("task_index"))
                if kind == "task_started":
                    details["retry"] = bool(event.get("retry"))
                    task_started[task_key] = time.monotonic()
                elif task_key in task_started:
                    details["elapsed_seconds"] = round(time.monotonic() - task_started.pop(task_key), 3)
                info = event.get("info") or {}
                if (isinstance(info.get("duration"), (int, float))
                        and math.isfinite(info["duration"])):
                    details["audio_seconds"] = round(info["duration"], 3)
            elif kind == "log":
                message = str(event.get("msg", ""))
                chunk = re.fullmatch(r"CrispASR: decoding audio (\d+\.\d+)–(\d+\.\d+) s", message)
                state = re.fullmatch(r"Worker state: stage=([a-z_]+) device=([a-z0-9_]+)", message)
                duration = re.fullmatch(r"Audio duration: (\d+\.\d+) s", message)
                memory = re.fullmatch(r"Available RAM: (\d+) MiB, weights: (\d+) MiB", message)
                gpu_memory = re.fullmatch(r"(cuda|metal|vulkan): (\d+) MiB free", message)
                recovery = re.match(r"CrispASR CUDA access violation at (\d+\.\d+) s", message)
                if chunk:
                    kind = "audio_window"
                    details = dict(start_seconds=float(chunk[1]), end_seconds=float(chunk[2]))
                elif state:
                    kind = "worker_state"
                    details = dict(stage=state[1], device=state[2])
                elif duration:
                    kind = "audio_decoded"
                    details = dict(audio_seconds=float(duration[1]))
                elif memory:
                    kind = "worker_memory"
                    details = dict(available_ram_mib=int(memory[1]), weights_mib=int(memory[2]))
                elif gpu_memory:
                    kind = "worker_gpu_memory"
                    details = dict(device=gpu_memory[1], available_vram_mib=int(gpu_memory[2]))
                elif recovery:
                    kind = "worker_recovery"
                    details = dict(device="cuda", position_seconds=float(recovery[1]))
                elif message == "GPU inference failed; retrying this task once on CPU.":
                    kind = "cpu_retry"
                else:
                    kind = None
            else:
                kind = None
            if kind:
                audit.write(kind, job_id=snapshot.job_id, user_id=snapshot.user_id, **details)
            deadline = time.monotonic() + self.config.client_idle_timeout_seconds
            while not cancel_event.is_set():
                try:
                    events.put(event, timeout=0.1)
                    return
                except queue.Full:
                    if time.monotonic() >= deadline:
                        logger.warning("%s: client stopped consuming results", snapshot.job_id)
                        audit.write("client_timeout", job_id=snapshot.job_id,
                                    user_id=snapshot.user_id, reason="result_delivery")
                        client_timeout.set()
                        cancel_event.set()
                        return

        def watch_client():
            while not watchdog_stop.wait(min(1.0, self.config.client_idle_timeout_seconds / 2)):
                with self._lock:
                    last = self._client_activity.get(snapshot.job_id)
                    if last is not None and time.monotonic() - last >= self.config.client_idle_timeout_seconds:
                        logger.warning("%s: client lease expired", snapshot.job_id)
                        audit.write("client_timeout", job_id=snapshot.job_id,
                                    user_id=snapshot.user_id, reason="lease_expired")
                        client_timeout.set()
                        self._cancel_locked(snapshot.job_id, token)
                        return

        def run() -> None:
            def timeout_job() -> None:
                logger.warning("%s: processing deadline exceeded", snapshot.job_id)
                audit.write("job_timeout", job_id=snapshot.job_id, user_id=snapshot.user_id)
                timed_out.set()
                self.cancel(snapshot.job_id, token)

            timer = threading.Timer(self.config.job_timeout_seconds, timeout_job)
            timer.daemon = True
            timer.start()
            watchdog = threading.Thread(target=watch_client, daemon=True)
            watchdog.start()
            error_code = None
            diagnostics = None
            try:
                self.scheduler.begin_processing(snapshot.job_id, token)
                self.processor.process(
                    snapshot, audio_path, emit, cancel_event.is_set
                )
            except Exception as error:
                if timed_out.is_set():
                    error_code = "job_timeout"
                elif cancel_event.is_set():
                    error_code = "job_cancelled"
                elif isinstance(error, InvalidTranscriptionAudio):
                    error_code = "invalid_audio"
                    diagnostics = {"reason": str(error)}
                    audit.write("processing_failed", job_id=snapshot.job_id,
                                user_id=snapshot.user_id, **audit.failure(error))
                elif isinstance(error, WorkerError) and error.classification == "worker_timeout":
                    error_code = "worker_timeout"
                    diagnostics = _failure_details(error)
                    audit.write("worker_timeout", job_id=snapshot.job_id,
                                user_id=snapshot.user_id, **audit.failure(error))
                else:
                    error_code = "server_job_failed"
                    diagnostics = _failure_details(error)
                    audit.write("processing_failed", job_id=snapshot.job_id,
                                user_id=snapshot.user_id, **audit.failure(error))
            finally:
                audit.write("processing_finished", job_id=snapshot.job_id, user_id=snapshot.user_id,
                            cancelled=cancel_event.is_set(), error_code=error_code,
                            elapsed_seconds=round(time.monotonic() - processing_started, 3),
                            client_timeout=client_timeout.is_set())
                timer.cancel()
                watchdog_stop.set()
                watchdog.join()
                # A timeout callback must finish before a new job can use the
                # shared processor; otherwise it could cancel that next job.
                timer.join()
                try:
                    audio_path.unlink(missing_ok=True)
                    audit.write("cleanup_completed", job_id=snapshot.job_id, user_id=snapshot.user_id)
                except OSError as error:
                    if error_code is None:
                        error_code = "server_job_failed"
                        diagnostics = {**_failure_details(error), "stage": "cleanup"}
                    audit.write("cleanup_failed", job_id=snapshot.job_id, user_id=snapshot.user_id,
                                **audit.failure(error))
                with self._lock:
                    self._cancel_events.pop(snapshot.job_id, None)
                    self._client_activity.pop(snapshot.job_id, None)
                    if cancel_event.is_set():
                        self.scheduler.cancel(snapshot.job_id, token)
                        self.scheduler.finish_cancel(snapshot.job_id, token)
                    elif error_code:
                        self.scheduler.fail(snapshot.job_id, token, error_code)
                    else:
                        self.scheduler.complete(snapshot.job_id, token)
                if not cancel_event.is_set():
                    result = {"type": "result", "ok": error_code is None}
                    if error_code is not None:
                        result["error"] = error_code
                    if diagnostics is not None:
                        result["diagnostics"] = diagnostics
                    emit(result)
                else:
                    try:
                        events.put_nowait({"type": "result", "ok": False,
                                           "error": ('job_timeout' if timed_out.is_set() else
                                                     'client_timeout' if client_timeout.is_set() else 'job_cancelled')})
                    except queue.Full:
                        pass
                try:
                    events.put(_END, timeout=1)
                except queue.Full:
                    pass
                finished.set()

        worker = threading.Thread(
            target=run, name=f"noscribe-{snapshot.job_id}", daemon=True
        )
        try:
            worker.start()
        except RuntimeError:
            with self._lock:
                self._cancel_events.pop(snapshot.job_id, None)
                self._client_activity.pop(snapshot.job_id, None)
                self.scheduler.cancel(snapshot.job_id, token)
                try:
                    audio_path.unlink(missing_ok=True)
                finally:
                    self.scheduler.finish_cancel(snapshot.job_id, token)
            raise

        def generate():
            completed_stream = False
            next_heartbeat = time.monotonic() + 5
            try:
                while True:
                    try:
                        event = events.get(timeout=0.1)
                    except queue.Empty:
                        if finished.is_set():
                            completed_stream = True
                            return
                        if heartbeat and time.monotonic() >= next_heartbeat:
                            next_heartbeat = time.monotonic() + 5
                            yield None
                        continue
                    if event is _END:
                        completed_stream = True
                        return
                    yield event
            finally:
                if not completed_stream and not finished.is_set():
                    try:
                        self.cancel(snapshot.job_id, token)
                    except JobNotFound:
                        pass

        return generate()

    def job_status(self, job_id, token):
        snapshot = self.scheduler.get(job_id, token)
        with self._lock:
            if job_id in self._client_activity:
                self._client_activity[job_id] = time.monotonic()
        return snapshot

    def cancel(self, job_id: str, token: str) -> JobSnapshot:
        with self._lock:
            return self._cancel_locked(job_id, token)

    def _cancel_locked(self, job_id, token):
        snapshot = self.scheduler.cancel(job_id, token)
        event = self._cancel_events.get(job_id)
        if event is not None:
            event.set()
            self.processor.cancel()
        return snapshot


def create_app(
    config: ServerConfig,
    processor: WorkflowProcessor,
    *,
    scheduler: JobScheduler | None = None,
) -> FastAPI:
    scheduler = scheduler or JobScheduler(
        max_queued=config.max_queued_jobs,
        reservation_ttl=config.reservation_ttl_seconds,
        upload_ready_ttl=config.upload_ready_ttl_seconds,
        terminal_ttl=config.terminal_job_ttl_seconds,
    )
    service = InferenceService(config, scheduler, processor)
    app = FastAPI(title="noScribe inference server", version="0.1.0")
    app.state.inference_service = service

    @app.middleware("http")
    async def no_store(request: Request, call_next):
        try:
            response = await call_next(request)
        except Exception as error:
            audit.write("request_failed", user_id=audit.identity(request, config),
                        **audit.failure(error))
            raise
        if response.status_code >= 400:
            route = request.scope.get("route")
            audit.write("request_rejected", user_id=audit.identity(request, config),
                        route=getattr(route, "path", "other"),
                        status=response.status_code)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(JobNotFound)
    async def unknown_job(_request: Request, _error: JobNotFound):
        return JSONResponse(status_code=404, content={"error": "unknown_job"})

    @app.exception_handler(InvalidJobState)
    async def invalid_state(_request: Request, error: InvalidJobState):
        return JSONResponse(
            status_code=409,
            content={"error": "invalid_job_state", "detail": str(error)},
        )

    @app.get("/noscribe/health")
    def health():
        return {"ok": True, "active_job": scheduler.active_job_id is not None}

    @app.get("/noscribe/models")
    def models():
        return {
            "protocol_version": NOSCRIBE_HTTP_API_PROTOCOL_VERSION,
            "server_version": app.version,
            "features": ["queued_workflows", OPUS_UPLOAD_FEATURE, "client_lease"],
            "client_lease_interval_seconds": min(15.0, config.client_idle_timeout_seconds / 3),
            "data": processor.list_models(),
        }

    @app.post("/noscribe/jobs", status_code=status.HTTP_202_ACCEPTED)
    async def reserve_job(request: Request):
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                declared_length = int(content_length)
            except ValueError as error:
                raise HTTPException(400, "Invalid Content-Length header.") from error
            if declared_length > MAX_RESERVATION_JSON_BYTES:
                raise HTTPException(413, "Reservation request is too large.")

        raw_body = bytearray()
        async for chunk in request.stream():
            raw_body.extend(chunk)
            if len(raw_body) > MAX_RESERVATION_JSON_BYTES:
                raise HTTPException(413, "Reservation request is too large.")
        try:
            body = JobBody.model_validate_json(raw_body)
        except ValidationError as error:
            raise HTTPException(422, "Invalid reservation request.") from error

        if body.audio.size > config.max_upload_bytes:
            raise HTTPException(413, "Reserved audio is too large.")
        filename = Path(body.audio.filename).name
        if Path(filename).suffix.casefold() not in AUDIO_UPLOAD_CONTENT_TYPES:
            raise HTTPException(400, "Server workflows require .flac or .opus audio.")
        operations = [task.type for task in body.tasks]
        if len(set(operations)) != len(operations):
            raise HTTPException(422, "A workflow may contain each task type once.")
        try:
            tasks = tuple(
                JobTask(task.type, task.model, task.options) for task in body.tasks
            )
            processor.validate_tasks(tasks)
            admission = scheduler.submit(
                tasks,
                audio_filename=filename,
                audio_size=body.audio.size, user_id=audit.identity(request, config),
            )
        except QueueFull as error:
            raise HTTPException(429, "The inference queue is full.") from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return {
            "job_id": admission.job_id,
            "job_token": admission.token,
            "state": admission.state,
            "position": admission.position,
        }

    @app.get("/noscribe/jobs/{job_id}")
    def job_status(
        job_id: str,
        x_noscribe_job_token: str = Header(alias="X-noScribe-Job-Token"),
    ):
        return _snapshot_response(service.job_status(job_id, x_noscribe_job_token))

    @app.delete("/noscribe/jobs/{job_id}")
    def cancel_job(
        job_id: str,
        x_noscribe_job_token: str = Header(alias="X-noScribe-Job-Token"),
    ):
        return _snapshot_response(service.cancel(job_id, x_noscribe_job_token))

    @app.post("/noscribe/jobs/{job_id}/audio")
    async def upload_audio(
        job_id: str,
        request: Request,
        x_noscribe_job_token: str = Header(alias="X-noScribe-Job-Token"),
    ):
        snapshot = scheduler.get(job_id, x_noscribe_job_token, renew=False)
        if snapshot.audio_size > config.max_upload_bytes:
            raise HTTPException(413, "Reserved audio is too large.")
        path = await service.receive_audio(
            request, snapshot, x_noscribe_job_token
        )
        return service.stream_processing(snapshot, x_noscribe_job_token, path,
                                         client_lease=request.headers.get("X-noScribe-Client-Lease") == "1")

    install_openai_transcription(app, service)
    return app


def _snapshot_response(snapshot: JobSnapshot) -> dict:
    value = {
        "job_id": snapshot.job_id,
        "state": snapshot.state,
        "position": snapshot.position,
        "tasks": [
            {
                "type": task.operation,
                "model": task.model,
                "options": dict(task.options),
            }
            for task in snapshot.tasks
        ],
    }
    if snapshot.upload_before is not None:
        value["upload_expires_in"] = max(
            0.0, snapshot.upload_before - time.monotonic()
        )
    if snapshot.error_code:
        value["error"] = snapshot.error_code
    return value
