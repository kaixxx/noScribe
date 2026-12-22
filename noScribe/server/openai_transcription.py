"""OpenAI-compatible multipart and response adapter for one transcription job."""

from __future__ import annotations

import asyncio
import tempfile
from contextlib import closing, suppress
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Iterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from python_multipart import MultipartParser
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import parse_options_header
from starlette.requests import ClientDisconnect

from ..inference import TranscriptionSegment
from .config import OPENAI_RESPONSE_FORMATS, OpenAITranscriptionConfig, transcription_language
from .jobs import InvalidJobState, JobNotFound, JobState, JobTask, QueueFull
from .openai_audio import OPENAI_AUDIO_SUFFIX

if TYPE_CHECKING:
    from .api import InferenceService


_FORM_OVERHEAD = 64 * 1024
_MAX_FIELD_BYTES = 4096
_FIELDS = frozenset({b"model", b"language", b"response_format", b"stream", b"temperature"})


class APIError(Exception):
    def __init__(
        self, message: str, *, status: int = 400, code: str = "invalid_request",
        param: str | None = None,
    ):
        super().__init__(message)
        self.status = status
        self.code = code
        self.param = param

    def response(self) -> JSONResponse:
        error_type = "invalid_request_error"
        if self.status == 429:
            error_type = "rate_limit_error"
        elif self.status >= 500:
            error_type = "server_error"
        return JSONResponse(
            status_code=self.status,
            content={"error": {
                "message": str(self),
                "type": error_type,
                "param": self.param,
                "code": self.code,
            }},
            headers={"Retry-After": "5"} if self.status == 429 else None,
        )


class TranscriptionForm:
    """Write the file part directly to a private, server-provided file."""

    def __init__(self, stream: BinaryIO, max_file_size: int):
        self.stream = stream
        self.max_file_size = max_file_size
        self.file_size = 0
        self.input_type = "other"
        self.fields: dict[bytes, str] = {}
        self.complete = False
        self._file_seen = False
        self._name = b""
        self._headers: dict[bytes, bytes] = {}
        self._header_name = bytearray()
        self._header_value = bytearray()
        self._value = bytearray()

    def parser(self, boundary: bytes) -> MultipartParser:
        return MultipartParser(
            boundary,
            {
                "on_header_field": lambda data, start, end: self._header_name.extend(data[start:end]),
                "on_header_value": lambda data, start, end: self._header_value.extend(data[start:end]),
                "on_header_end": self._header_end,
                "on_headers_finished": self._begin_part,
                "on_part_data": self._part_data,
                "on_part_end": self._end_part,
                "on_end": self._end,
            },
            max_header_count=8,
            max_header_size=_MAX_FIELD_BYTES,
        )

    def _header_end(self) -> None:
        name = bytes(self._header_name).lower()
        if name in self._headers:
            raise APIError("Duplicate multipart header.")
        self._headers[name] = bytes(self._header_value)
        self._header_name.clear()
        self._header_value.clear()

    def _begin_part(self) -> None:
        disposition, options = parse_options_header(self._headers.get(b"content-disposition"))
        self._headers.clear()
        name = options.get(b"name", b"")
        if disposition.lower() != b"form-data" or not name:
            raise APIError("Invalid multipart form field.")
        if name == b"file":
            if self._file_seen or not options.get(b"filename"):
                raise APIError("Send exactly one file upload.", param="file")
            self._file_seen = True
            from .audit import file_type
            self.input_type = file_type(options[b"filename"].decode("utf-8", errors="replace"))
        elif name not in _FIELDS:
            raise APIError("The multipart request contains an unsupported field.")
        elif name in self.fields or b"filename" in options:
            raise APIError("Expected one text value for this field.", param=name.decode("ascii"))
        self._name = name

    def _part_data(self, data: bytes, start: int, end: int) -> None:
        size = end - start
        if self._name == b"file":
            self.file_size += size
            if self.file_size > self.max_file_size:
                raise _upload_limit_error()
            self.stream.write(memoryview(data)[start:end])
        else:
            if len(self._value) + size > _MAX_FIELD_BYTES:
                raise APIError("Multipart field is too large.", param=self._name.decode("ascii"))
            self._value.extend(data[start:end])

    def _end_part(self) -> None:
        if self._name != b"file":
            self.fields[self._name] = self._value.decode("utf-8")
            self._value.clear()

    def _end(self) -> None:
        self.complete = True


def _upload_limit_error() -> APIError:
    return APIError("Audio upload is too large.", status=413, code="file_too_large", param="file")


async def _read_form(
    request: Request, stream: BinaryIO, max_file_size: int, upload_timeout: float
) -> TranscriptionForm:
    content_type, options = parse_options_header(request.headers.get("content-type"))
    boundary = options.get(b"boundary", b"")
    if content_type.lower() != b"multipart/form-data" or not 1 <= len(boundary) <= 70:
        raise APIError("Use multipart/form-data with a valid boundary.")
    body_limit = max_file_size + _FORM_OVERHEAD
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared_size = int(content_length)
            if declared_size < 0:
                raise ValueError
        except ValueError as error:
            raise APIError("Invalid Content-Length header.") from error
        if declared_size > body_limit:
            raise _upload_limit_error()

    form = TranscriptionForm(stream, max_file_size)
    parser = form.parser(boundary)
    body_size = 0
    try:
        async with asyncio.timeout(upload_timeout):
            async for chunk in request.stream():
                body_size += len(chunk)
                if body_size > body_limit:
                    raise _upload_limit_error()
                parser.write(chunk)
            parser.finalize()
    except TimeoutError as error:
        raise APIError("Audio upload timed out.", status=408, code="upload_timeout") from error
    except (MultipartParseError, UnicodeError) as error:
        raise APIError("Malformed multipart form data.") from error
    if not form.complete:
        raise APIError("Incomplete multipart form data.")
    if not form.file_size:
        raise APIError("A non-empty audio file is required.", param="file")
    return form


def _job_options(
    fields: dict[bytes, str], defaults: OpenAITranscriptionConfig
) -> tuple[JobTask, str]:
    if fields.get(b"stream", "false").lower() != "false":
        raise APIError("Streaming is unavailable for this endpoint.", param="stream")
    try:
        temperature = float(fields.get(b"temperature", "0"))
    except ValueError:
        temperature = None
    if temperature != 0:
        raise APIError("Only the default temperature of 0 is supported.", param="temperature")
    response_format = fields.get(b"response_format", defaults.response_format)
    if response_format not in OPENAI_RESPONSE_FORMATS:
        raise APIError("Supported response formats are json, text, srt and vtt.", param="response_format")
    try:
        language = transcription_language(fields.get(b"language", defaults.language))
    except ValueError as error:
        raise APIError(str(error), param="language") from error
    model = fields.get(b"model", defaults.model)
    if model == "whisper-1":
        model = defaults.model
    elif model == "precise":
        model = "local-crispasr/precise"
    try:
        task = JobTask("transcription", model, {
            "language": language,
            "include_disfluencies": defaults.include_disfluencies,
        })
    except ValueError as error:
        raise APIError("Invalid transcription model ID.", param="model") from error
    return task, response_format


def _collect(events: Iterator[dict]) -> list[TranscriptionSegment]:
    segments = []
    result = None
    with closing(events):
        for event in events:
            if event["type"] == "task_started" and event.get("retry"):
                segments.clear()
            elif event["type"] == "segment":
                segments.append(TranscriptionSegment.from_mapping(event["segment"]))
            elif event["type"] == "result":
                result = event
    if result and result["ok"]:
        return segments
    error = result.get("error") if result else None
    if error == "invalid_audio":
        raise APIError(result["diagnostics"]["reason"], code=error, param="file")
    if error in {"job_timeout", "worker_timeout", "client_timeout"}:
        raise APIError("Transcription timed out.", status=504, code=error)
    if error == "job_cancelled":
        raise APIError("Transcription was cancelled.", status=409, code=error)
    raise APIError("Transcription failed.", status=500, code="server_job_failed")


def _timestamp(seconds: float, separator: str) -> str:
    whole_seconds, milliseconds = divmod(max(0, round(seconds * 1000)), 1000)
    minutes, seconds = divmod(whole_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}{separator}{milliseconds:03}"


def _render(segments: list[TranscriptionSegment], response_format: str) -> Response:
    if response_format in {"json", "text"}:
        text = "".join(segment.text for segment in segments).strip()
        return JSONResponse({"text": text}) if response_format == "json" else PlainTextResponse(text)

    vtt = response_format == "vtt"
    separator = "." if vtt else ","
    cues = []
    for segment in segments:
        text = " ".join(segment.text.split())
        if text:
            if vtt:
                text = escape(text, quote=False)
            start_seconds = max(0, segment.start)
            start = _timestamp(start_seconds, separator)
            end = _timestamp(max(segment.end, start_seconds + 0.001), separator)
            cues.append(f"{len(cues) + 1}\n{start} --> {end}\n{text}\n\n")
    if vtt:
        return PlainTextResponse("WEBVTT\n\n" + "".join(cues), media_type="text/vtt")
    return PlainTextResponse("".join(cues))


async def _wait_for_disconnect(request: Request) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def _run_job(
    request: Request, service: InferenceService, path: Path, size: int, task: JobTask,
    input_type: str = "other",
) -> list[TranscriptionSegment]:
    scheduler = service.scheduler
    admission = None
    disconnect = None
    collector = None
    try:
        from . import audit
        admission = scheduler.submit((task,), audio_filename=path.name, audio_size=size,
                                     user_id=audit.identity(request, service.config),
                                     input_type=input_type)
        job_id, token = admission.job_id, admission.token
        disconnect = asyncio.create_task(_wait_for_disconnect(request))
        snapshot = scheduler.get(job_id, token)
        poll_interval = min(0.25, scheduler.reservation_ttl / 2, scheduler.upload_ready_ttl / 2)
        while snapshot.state is JobState.QUEUED:
            await asyncio.wait({disconnect}, timeout=poll_interval)
            if disconnect.done():
                raise ClientDisconnect
            snapshot = scheduler.get(job_id, token)
        snapshot = scheduler.begin_upload(job_id, token)
        events = service.processing_events(snapshot, token, path)
        collector = asyncio.create_task(asyncio.to_thread(_collect, events))
        done, _ = await asyncio.wait({disconnect, collector}, return_when=asyncio.FIRST_COMPLETED)
        if disconnect in done:
            raise ClientDisconnect
        return collector.result()
    finally:
        if disconnect is not None:
            disconnect.cancel()
        try:
            if collector is None:
                try:
                    path.unlink(missing_ok=True)
                finally:
                    if admission is not None:
                        with suppress(JobNotFound):
                            if scheduler.cancel(job_id, token).state is JobState.CANCELING:
                                scheduler.finish_cancel(job_id, token)
            elif not collector.done():
                with suppress(JobNotFound):
                    await asyncio.to_thread(service.cancel, job_id, token)
        finally:
            await asyncio.gather(
                *(future for future in (disconnect, collector) if future is not None),
                return_exceptions=True,
            )


def install_openai_transcription(app: FastAPI, service: InferenceService) -> None:
    config = service.config
    defaults = config.openai_transcription
    pending = asyncio.Semaphore(defaults.max_pending_requests)
    max_file_size = min(defaults.max_upload_bytes, config.max_upload_bytes)

    @app.post("/v1/audio/transcriptions")
    async def create_transcription(request: Request):
        # Reject excess requests before reading the body or allocating tmpfs.
        if pending.locked():
            return APIError("Too many pending transcriptions.", status=429, code="queue_full").response()
        async with pending:
            path = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb", prefix="upload-", suffix=OPENAI_AUDIO_SUFFIX,
                    dir=config.runtime_dir, delete=False,
                ) as stream:
                    path = Path(stream.name)
                    form = await _read_form(request, stream, max_file_size, config.upload_timeout_seconds)
                task, response_format = _job_options(form.fields, defaults)
                try:
                    service.processor.validate_tasks((task,))
                except ValueError as error:
                    raise APIError(
                        "Unknown or unavailable transcription model.",
                        status=404, code="model_not_found", param="model",
                    ) from error
                audio_path, path = path, None  # The job now owns cleanup.
                segments = await _run_job(request, service, audio_path, form.file_size, task,
                                          form.input_type)
                return _render(segments, response_format)
            except APIError as error:
                return error.response()
            except QueueFull:
                return APIError("The inference queue is full.", status=429, code="queue_full").response()
            except (JobNotFound, InvalidJobState):
                return APIError("The job reservation expired.", status=409, code="job_expired").response()
            except ClientDisconnect:
                return APIError("The client disconnected.", status=499, code="client_disconnected").response()
            except OSError:
                return APIError("Temporary audio storage is unavailable.", status=507, code="storage_error").response()
            finally:
                if path is not None:
                    path.unlink(missing_ok=True)
