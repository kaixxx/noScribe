"""Remote backend adapter for the streaming noScribe HTTP API."""

from __future__ import annotations

import json
import mimetypes
import threading
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterable

import requests
from urllib3.exceptions import DecodeError, ProtocolError, ReadTimeoutError, SSLError

from ...inference import (
    DiarizationSegment,
    DiarizationResult,
    InferenceCancelled,
    InferenceWorkflowRequest,
    InferenceWorkflowResult,
    InferenceWorkerError,
    TranscriptionInfo,
    TranscriptionSegment,
)
from ...http_api_protocol import (
    AUDIO_UPLOAD_CONTENT_TYPES,
    NOSCRIBE_HTTP_API_PROTOCOL_VERSION,
    OPUS_UPLOAD_FEATURE,
)
from ...models import ModelDescriptor, ModelRef
from ..manifest import PLUGIN_PROTOCOL_VERSION, PluginManifest
from ..protocol import validate_worker_event
from ..remote_profiles import RemoteBackendProfile


NOSCRIBE_HTTP_DRIVER = "noscribe-http-v1"
_MODEL_TIMEOUT = (3.05, 10)
_REQUEST_TIMEOUT = (10, None)
_CANCEL_TIMEOUT = (3.05, 5)
_QUEUE_POLL_INTERVAL = 0.5
_UPLOAD_CHUNK_SIZE = 64 * 1024


class _CancelableUpload:
    """File-like request body that observes cancellation between chunks."""

    def __init__(self, stream, cancel_event: threading.Event):
        self._stream = stream
        self._cancel_event = cancel_event

    def read(self, size: int = -1):
        if self._cancel_event.is_set():
            raise InferenceCancelled("Inference canceled")
        if size < 0 or size > _UPLOAD_CHUNK_SIZE:
            size = _UPLOAD_CHUNK_SIZE
        data = self._stream.read(size)
        if self._cancel_event.is_set():
            raise InferenceCancelled("Inference canceled")
        return data

    def close(self) -> None:
        self._stream.close()

    def __getattr__(self, name):
        return getattr(self._stream, name)


class RemoteHttpPlugin:
    """Expose one configured remote server through the backend interface."""

    def __init__(
        self,
        profile: RemoteBackendProfile,
        *,
        session: requests.Session | None = None,
    ):
        if profile.driver != NOSCRIBE_HTTP_DRIVER:
            raise ValueError(f"Unsupported remote backend driver: {profile.driver!r}")
        self.profile = profile
        self._session = session or requests.Session()
        self._cancel_event = threading.Event()
        self._active_lock = threading.Lock()
        self._models_lock = threading.Lock()
        self._active_response: requests.Response | None = None
        self._active_upload: _CancelableUpload | None = None
        self._active_job_id: str | None = None
        self._active_job_token: str | None = None
        self._models, server_version, features = self._fetch_models()
        self.supports_workflows = "queued_workflows" in features
        self.supports_opus_upload = OPUS_UPLOAD_FEATURE in features
        capabilities = frozenset(
            capability
            for model in self._models
            for capability in model.capabilities
        )
        self.manifest = PluginManifest.from_mapping({
            "id": profile.id,
            "name": profile.name,
            "version": server_version,
            "protocol_version": PLUGIN_PROTOCOL_VERSION,
            "engine": None,
            "execution": {
                "type": "remote",
                "driver": NOSCRIBE_HTTP_DRIVER,
            },
            "capabilities": sorted(capabilities),
        })

    def list_models(self) -> list[ModelDescriptor]:
        with self._models_lock:
            return list(self._models)

    @property
    def audio_upload_suffix(self) -> str:
        with self._models_lock:
            if self.profile.compression and self.supports_workflows and self.supports_opus_upload:
                return ".opus"
            return ".flac"

    def refresh_models(self) -> None:
        """Advertise only models confirmed by the latest discovery request."""
        try:
            models, server_version, features = self._fetch_models()
        except Exception:
            # Keep the profile/session for retries, but do not offer stale
            # models or workflow capabilities while the server is unavailable.
            with self._models_lock:
                self._models = []
                self.supports_workflows = False
                self.supports_opus_upload = False
                self.manifest = replace(self.manifest, capabilities=frozenset())
            raise
        capabilities = frozenset(
            capability for model in models for capability in model.capabilities
        )
        with self._models_lock:
            self._models = models
            self.supports_workflows = "queued_workflows" in features
            self.supports_opus_upload = OPUS_UPLOAD_FEATURE in features
            self.manifest = replace(
                self.manifest,
                version=server_version,
                capabilities=capabilities,
            )

    def transcribe(
        self,
        request,
        on_segment: Callable[[TranscriptionSegment], None],
        on_log=lambda _level, _message: None,
        on_status=lambda _message_id, _params, _level: None,
        on_progress=lambda _percent, _detail: None,
        is_cancelled=lambda: False,
        on_reset=None,
    ) -> TranscriptionInfo:
        if self.supports_workflows:
            def handle(event):
                if event.get("operation") not in {None, "transcription"}:
                    return
                event_type = event.get("type")
                if event_type == "task_started" and event.get("retry") and on_reset is not None:
                    on_reset()
                elif event_type == "segment" and on_reset is not None:
                    on_segment(TranscriptionSegment.from_mapping(
                        event.get("segment") or {}
                    ))
                elif event_type == "log":
                    on_log(str(event.get("level", "info")), str(event.get("msg", "")))
                elif event_type == "status":
                    on_status(
                        str(event.get("message_id", "")),
                        event.get("params") or {},
                        str(event.get("level", "info")),
                    )
                elif event_type == "progress" and event.get("pct") is not None:
                    on_progress(float(event["pct"]), event.get("detail"))

            result = self.run_workflow(
                InferenceWorkflowRequest(
                    audio_path=request.audio_path, transcription=request
                ),
                on_event=handle,
                is_cancelled=is_cancelled,
            )
            if result.transcription_info is None:
                raise InferenceWorkerError("Remote transcription returned no metadata.")
            if on_reset is None:
                # Consumers without rollback support receive only the final
                # attempt's segments; desktop consumers can keep streaming.
                for segment in result.transcription_segments:
                    on_segment(segment)
            return result.transcription_info

        fields = {
            "model": request.model.model_id,
            "multilingual": _form_bool(request.multilingual),
            "include_disfluencies": _form_bool(request.include_disfluencies),
            "response_format": "noscribe_jsonl",
        }
        if request.extensions or request.diarization is not None:
            raise ValueError("This server requires queued workflows for extended requests.")
        if request.language:
            fields["language"] = request.language

        streamed_segments = False
        result = None
        for event in self._stream_audio_request(
            "/v1/audio/transcriptions",
            request.audio_path,
            fields,
            is_cancelled,
        ):
            event_type = event["type"]
            if event_type == "log":
                on_log(str(event.get("level", "info")), str(event.get("msg", "")))
            elif event_type == "status":
                on_status(
                    str(event.get("message_id", "")),
                    event.get("params") or {},
                    str(event.get("level", "info")),
                )
            elif event_type == "progress":
                if event.get("pct") is not None:
                    on_progress(float(event["pct"]), event.get("detail"))
            elif event_type == "segment":
                streamed_segments = True
                on_segment(TranscriptionSegment.from_mapping(event.get("segment") or {}))
            elif event_type == "result":
                result = self._require_success(event, "Transcription failed")

        if result is None:
            raise InferenceWorkerError("Remote transcription ended without a result.")
        if not streamed_segments:
            for segment in result.get("segments") or []:
                on_segment(TranscriptionSegment.from_mapping(segment))
        info = result.get("info") or {
            key: result.get(key)
            for key in ("duration", "language", "language_probability", "sample_rate")
            if result.get(key) is not None
        }
        return TranscriptionInfo.from_mapping(info)

    def diarize(
        self,
        request,
        on_log=lambda _level, _message: None,
        on_progress=lambda _step, _percent: None,
        is_cancelled=lambda: False,
    ) -> DiarizationResult:
        if self.supports_workflows:
            def handle(event):
                if event.get("operation") not in {None, "diarization"}:
                    return
                event_type = event.get("type")
                if event_type == "log":
                    on_log(str(event.get("level", "info")), str(event.get("msg", "")))
                elif event_type == "progress":
                    on_progress(str(event.get("step", "")), int(event.get("pct", 0)))

            result = self.run_workflow(
                InferenceWorkflowRequest(
                    audio_path=request.audio_path, diarization=request
                ),
                on_event=handle,
                is_cancelled=is_cancelled,
            )
            return result.diarization if result.diarization is not None else DiarizationResult()

        if request.extensions:
            raise ValueError("This server requires queued workflows for extended requests.")
        fields = {
            "model": request.model.model_id,
            "response_format": "noscribe_jsonl",
        }
        if request.num_speakers is not None:
            fields["num_speakers"] = str(request.num_speakers)

        segments: list[DiarizationSegment] = []
        result = None
        for event in self._stream_audio_request(
            "/v1/audio/diarizations",
            request.audio_path,
            fields,
            is_cancelled,
        ):
            event_type = event["type"]
            if event_type == "log":
                on_log(str(event.get("level", "info")), str(event.get("msg", "")))
            elif event_type == "progress":
                on_progress(str(event.get("step", "")), int(event.get("pct", 0)))
            elif event_type == "segment":
                segments.append(_diarization_segment(event.get("segment") or {}))
            elif event_type == "result":
                result = self._require_success(event, "Diarization failed")

        if result is None:
            raise InferenceWorkerError("Remote diarization ended without a result.")
        if not segments:
            segments = [
                _diarization_segment(segment)
                for segment in (result.get("segments") or [])
            ]
        return DiarizationResult(tuple(segments), dict(result.get("extensions") or {}))

    def run_workflow(
        self,
        request: InferenceWorkflowRequest,
        on_event=lambda _event: None,
        on_transcription_segment=lambda _segment: None,
        on_diarization_result=lambda _segments: None,
        is_cancelled=lambda: False,
    ) -> InferenceWorkflowResult:
        if not self.supports_workflows:
            raise InferenceWorkerError(
                "Remote server does not support queued workflows."
            )
        path = Path(request.audio_path)
        suffix = path.suffix.casefold()
        content_type = AUDIO_UPLOAD_CONTENT_TYPES.get(suffix)
        if content_type is None:
            raise InferenceWorkerError(
                "Remote inference requires a locally prepared FLAC or Opus audio file."
            )
        if suffix == ".opus" and not self.supports_opus_upload:
            raise InferenceWorkerError("Remote server does not support Opus uploads.")
        tasks = []
        if request.diarization is not None:
            options = {}
            if request.diarization.extensions:
                options["extensions"] = request.diarization.extensions
            if request.diarization.num_speakers is not None:
                options["num_speakers"] = request.diarization.num_speakers
            tasks.append({
                "type": "diarization",
                "model": request.diarization.model.model_id,
                "options": options,
            })
        if request.transcription is not None:
            options = {
                "multilingual": bool(request.transcription.multilingual),
                "include_disfluencies": bool(
                    request.transcription.include_disfluencies
                ),
            }
            if request.transcription.extensions:
                options["extensions"] = request.transcription.extensions
            if request.transcription.diarization is not None:
                options["diarization"] = request.transcription.diarization.to_mapping(seconds=True)
            if request.transcription.language:
                options["language"] = request.transcription.language
            tasks.append({
                "type": "transcription",
                "model": request.transcription.model.model_id,
                "options": options,
            })

        self._cancel_event.clear()
        try:
            response = self._session.post(
                f"{self.profile.url}/v1/audio/jobs",
                headers={**self._headers(), "Content-Type": "application/json"},
                json={
                    "tasks": tasks,
                    "audio": {"filename": path.name, "size": path.stat().st_size},
                },
                timeout=_MODEL_TIMEOUT,
            )
            self._raise_for_status(response, "Could not reserve remote job")
            admission = response.json()
            job_id = _required_response_string(admission, "job_id")
            job_token = _required_response_string(admission, "job_token")
            with self._active_lock:
                self._active_job_id = job_id
                self._active_job_token = job_token

            state = str(admission.get("state") or "")
            while state == "queued":
                if self._cancel_event.wait(_QUEUE_POLL_INTERVAL) or is_cancelled():
                    self.cancel()
                    raise InferenceCancelled("Inference canceled")
                status_response = self._session.get(
                    f"{self.profile.url}/v1/audio/jobs/{job_id}",
                    headers=self._job_headers(job_token),
                    timeout=_MODEL_TIMEOUT,
                )
                self._raise_for_status(status_response, "Remote queue status failed")
                status_value = status_response.json()
                state = str(status_value.get("state") or "")
                on_event({
                    "type": "status",
                    "message_id": "server_queue_wait",
                    "params": {"position": status_value.get("position", 0)},
                    "level": "info",
                })
            if state != "ready_for_upload":
                raise InferenceWorkerError(f"Remote job entered state {state!r}.")
            if self._cancel_event.is_set() or is_cancelled():
                self.cancel()
                raise InferenceCancelled("Inference canceled")

            on_event({
                "type": "status",
                "message_id": "streaming_audio",
                "params": {},
                "level": "info",
            })
            audio_stream = _CancelableUpload(path.open("rb"), self._cancel_event)
            with self._active_lock:
                self._active_upload = audio_stream
            try:
                response = self._session.post(
                    f"{self.profile.url}/v1/audio/jobs/{job_id}/audio",
                    headers={
                        **self._job_headers(job_token),
                        "Content-Type": content_type,
                        "Content-Length": str(path.stat().st_size),
                    },
                    data=audio_stream,
                    stream=True,
                    timeout=_REQUEST_TIMEOUT,
                )
            finally:
                with self._active_lock:
                    if self._active_upload is audio_stream:
                        self._active_upload = None
                audio_stream.close()
            self._raise_for_status(response, "Remote audio upload failed")
            with self._active_lock:
                self._active_response = response

            transcription_segments = []
            transcription_info = None
            diarization = None
            final_result = None
            try:
                for line in _iter_lines(response):
                    if self._cancel_event.is_set() or is_cancelled():
                        self.cancel()
                        raise InferenceCancelled("Inference canceled")
                    if not line:
                        continue
                    event = _workflow_event(line)
                    if event["type"] == "task_started" and event.get("operation") == "transcription":
                        transcription_segments.clear()
                        transcription_info = None
                    on_event(event)
                    if (
                        event["type"] == "segment"
                        and event.get("operation") == "transcription"
                    ):
                        segment = TranscriptionSegment.from_mapping(
                            event.get("segment") or {}
                        )
                        transcription_segments.append(segment)
                        on_transcription_segment(segment)
                    elif event["type"] == "task_result":
                        self._require_success(event, "Remote task failed")
                        if event.get("operation") == "diarization":
                            diarization = DiarizationResult.from_mapping(event, seconds=True)
                            on_diarization_result(diarization)
                        elif event.get("operation") == "transcription":
                            transcription_info = TranscriptionInfo.from_mapping(
                                event.get("info") or {}
                            )
                    elif event["type"] == "result":
                        final_result = self._require_success(
                            event, "Remote workflow failed"
                        )
            finally:
                response.close()
            if final_result is None:
                raise InferenceWorkerError("Remote workflow ended without a result.")
            return InferenceWorkflowResult(
                transcription_info=transcription_info,
                transcription_segments=tuple(transcription_segments),
                diarization=diarization,
            )
        except InferenceCancelled:
            raise
        except InferenceWorkerError as error:
            if not error.user_message_id:
                error.user_message_id = "err_remote_backend_connection"
                error.user_message_params = {"name": self.profile.name}
            raise
        except (OSError, requests.RequestException, ValueError) as error:
            if self._cancel_event.is_set() or is_cancelled():
                raise InferenceCancelled("Inference canceled") from error
            raise self._remote_connection_error(
                f"Remote workflow failed: {error}"
            ) from error
        finally:
            with self._active_lock:
                self._active_response = None
                self._active_job_id = None
                self._active_job_token = None

    def cancel(self) -> None:
        self._cancel_event.set()
        with self._active_lock:
            response = self._active_response
            upload = self._active_upload
            job_id = self._active_job_id
            job_token = self._active_job_token
        if upload is not None:
            upload.close()
        if response is not None:
            response.close()
        if job_id:
            try:
                requests.delete(
                    (
                        f"{self.profile.url}/v1/audio/jobs/{job_id}"
                        if job_token
                        else f"{self.profile.url}/v1/jobs/{job_id}"
                    ),
                    headers=(
                        self._job_headers(job_token)
                        if job_token else self._headers()
                    ),
                    timeout=_CANCEL_TIMEOUT,
                )
            except requests.RequestException:
                pass

    def close(self) -> None:
        self.cancel()
        self._session.close()

    def _fetch_models(self) -> tuple[tuple[ModelDescriptor, ...], str, frozenset[str]]:
        try:
            response = self._session.get(
                f"{self.profile.url}/v1/models",
                headers=self._headers(),
                timeout=_MODEL_TIMEOUT,
            )
            self._raise_for_status(response, "Could not retrieve remote models")
            payload = response.json()
        except (requests.RequestException, ValueError) as error:
            if isinstance(error, InferenceWorkerError):
                raise
            raise self._remote_connection_error(
                f"Could not retrieve models from {self.profile.name}: {error}"
            ) from error

        if not isinstance(payload, dict):
            raise InferenceWorkerError("Remote model response must be a JSON object.")
        protocol_version = payload.get("protocol_version")
        if (
            not isinstance(protocol_version, int)
            or isinstance(protocol_version, bool)
            or protocol_version != NOSCRIBE_HTTP_API_PROTOCOL_VERSION
        ):
            raise InferenceWorkerError(
                f"Remote server uses protocol {protocol_version!r}; "
                f"this app supports {NOSCRIBE_HTTP_API_PROTOCOL_VERSION}.",
                user_message_id="err_remote_backend_connection",
                user_message_params={"name": self.profile.name},
            )
        raw_models = payload.get("data", payload.get("models"))
        if not isinstance(raw_models, list):
            raise InferenceWorkerError("Remote model response has no model list.")

        models = []
        seen_ids = set()
        supported_capabilities = {"transcription", "diarization"}
        for value in raw_models:
            if not isinstance(value, dict):
                raise InferenceWorkerError("Remote model entries must be JSON objects.")
            raw_capabilities = value.get("capabilities")
            if raw_capabilities is None:
                continue
            if not isinstance(raw_capabilities, list) or not all(
                isinstance(capability, str) for capability in raw_capabilities
            ):
                raise InferenceWorkerError(
                    "Remote model capabilities must be a list of strings."
                )
            capabilities = frozenset(raw_capabilities)
            capabilities &= supported_capabilities
            if not capabilities:
                continue
            model_id = value.get("id")
            if not isinstance(model_id, str) or not model_id or ":" in model_id:
                raise InferenceWorkerError("Remote model IDs must be non-empty strings without ':'.")
            if model_id in seen_ids:
                raise InferenceWorkerError(f"Duplicate remote model ID: {model_id!r}")
            seen_ids.add(model_id)
            display_name = value.get("name") or model_id
            engine = value.get("engine") or "remote"
            models.append(ModelDescriptor(
                ref=ModelRef(self.profile.id, model_id),
                display_name=str(display_name),
                engine=str(engine),
                capabilities=capabilities,
            ))
        if not models:
            raise InferenceWorkerError("Remote server offers no supported inference models.")
        raw_features = payload.get("features") or []
        if not isinstance(raw_features, list) or not all(
            isinstance(feature, str) for feature in raw_features
        ):
            raise InferenceWorkerError("Remote server features must be a list of strings.")
        return (
            tuple(models),
            str(payload.get("server_version") or "unknown"),
            frozenset(raw_features),
        )

    def _stream_audio_request(
        self,
        endpoint: str,
        audio_path: str,
        fields: dict[str, str],
        is_cancelled: Callable[[], bool],
    ) -> Iterable[dict]:
        self._cancel_event.clear()
        path = Path(audio_path)
        if path.suffix.lower() != ".flac":
            raise InferenceWorkerError(
                "Remote inference requires a locally prepared FLAC audio file."
            )
        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        try:
            with path.open("rb") as audio_stream:
                response = self._session.post(
                    f"{self.profile.url}{endpoint}",
                    headers=self._headers(),
                    data=fields,
                    files={"file": (path.name, audio_stream, mime_type)},
                    stream=True,
                    timeout=_REQUEST_TIMEOUT,
                )
            self._raise_for_status(response, "Remote inference request failed")
            with self._active_lock:
                self._active_response = response
                self._active_job_id = response.headers.get("X-noScribe-Job-ID")
            try:
                for line in _iter_lines(response):
                    if self._cancel_event.is_set() or is_cancelled():
                        self.cancel()
                        raise InferenceCancelled("Inference canceled")
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                        yield validate_worker_event(event)
                    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
                        raise InferenceWorkerError(
                            f"Invalid event from remote backend: {error}"
                        ) from error
            finally:
                response.close()
                with self._active_lock:
                    if self._active_response is response:
                        self._active_response = None
                        self._active_job_id = None
        except InferenceCancelled:
            raise
        except InferenceWorkerError as error:
            if not error.user_message_id:
                error.user_message_id = "err_remote_backend_connection"
                error.user_message_params = {"name": self.profile.name}
            raise
        except (OSError, requests.RequestException) as error:
            if self._cancel_event.is_set() or is_cancelled():
                raise InferenceCancelled("Inference canceled") from error
            raise self._remote_connection_error(
                f"Remote inference request failed: {error}"
            ) from error

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.profile.api_key}",
            "Accept": "application/x-ndjson",
        }

    def _job_headers(self, token: str) -> dict[str, str]:
        return {**self._headers(), "X-noScribe-Job-Token": token}

    def _require_success(self, event: dict, fallback: str) -> dict:
        if not event.get("ok"):
            message = str(event.get("error") or fallback)
            diagnostics = event.get("diagnostics")
            if isinstance(diagnostics, dict) and diagnostics:
                details = ", ".join(f"{key}={value}" for key, value in diagnostics.items())
                message = f"{message} ({details})"
            raise InferenceWorkerError(
                message,
                event.get("trace"),
                user_message_id="err_remote_backend_job",
                user_message_params={"name": self.profile.name},
            )
        return event

    def _raise_for_status(self, response: requests.Response, prefix: str) -> None:
        if response.ok:
            return
        detail = response.text.strip()[:500]
        suffix = f": {detail}" if detail else ""
        raise InferenceWorkerError(
            f"{prefix} (HTTP {response.status_code}){suffix}",
            user_message_id="err_remote_backend_connection",
            user_message_params={"name": self.profile.name},
        )

    def _remote_connection_error(self, message: str) -> InferenceWorkerError:
        return InferenceWorkerError(
            message,
            user_message_id="err_remote_backend_connection",
            user_message_params={"name": self.profile.name},
        )


def _iter_lines(response):
    """The response body line by line, each line as soon as it has arrived.

    requests' iter_lines(chunk_size=1) delivers promptly, but it joins its
    buffer anew for every byte, so a line costs time quadratic in its length:
    a 200 kB event took 27 s, and a diarization result that carries speaker
    probabilities (several MB per hour of audio) never arrived. read1 returns
    whatever has arrived, up to 64 kB, so lines still come as soon as they are
    sent, and each byte is looked at once. urllib3's errors are raised as
    requests' own, as iter_lines raises them, so a dropped connection or a
    cancel still reaches the handlers that catch requests.RequestException;
    so is the AttributeError a read raises once cancel() has closed the
    response under it."""
    read1 = getattr(response.raw, "read1", None)
    if read1 is None:  # a urllib3 without read1
        yield from response.iter_lines(chunk_size=1)
        return
    buffer = bytearray()
    while True:
        try:
            data = read1(65536, decode_content=True)
        except ProtocolError as error:
            raise requests.exceptions.ChunkedEncodingError(error) from error
        except DecodeError as error:
            raise requests.exceptions.ContentDecodingError(error) from error
        except ReadTimeoutError as error:
            raise requests.exceptions.ConnectionError(error) from error
        except SSLError as error:
            raise requests.exceptions.SSLError(error) from error
        except AttributeError as error:
            if not getattr(response.raw, "closed", False):
                raise
            raise requests.exceptions.ConnectionError("the response was closed") from error
        if not data:
            break
        scan, start = len(buffer), 0
        buffer += data
        while (end := buffer.find(b"\n", scan)) >= 0:
            yield bytes(buffer[start:end]).rstrip(b"\r")
            start = scan = end + 1
        del buffer[:start]
    if buffer:
        yield bytes(buffer)


def _form_bool(value: bool) -> str:
    return "true" if value else "false"


def _diarization_segment(value: dict) -> DiarizationSegment:
    return DiarizationSegment(
        start_ms=round(float(value.get("start") or 0) * 1000),
        end_ms=round(float(value.get("end") or 0) * 1000),
        label=str(value.get("speaker") or value.get("label") or ""),
        extensions=dict(value.get("extensions") or {}),
    )


def _required_response_string(value: dict, key: str) -> str:
    item = value.get(key)
    if not isinstance(item, str) or not item:
        raise InferenceWorkerError(f"Remote response has no {key!r}.")
    return item


def _workflow_event(line: bytes) -> dict:
    try:
        event = json.loads(line)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise InferenceWorkerError(f"Invalid event from remote backend: {error}") from error
    if not isinstance(event, dict) or event.get("type") not in {
        "log", "status", "progress", "segment", "task_started",
        "task_result", "result",
    }:
        raise InferenceWorkerError("Invalid workflow event from remote backend.")
    if event["type"] in {"task_result", "result"} and "ok" not in event:
        raise InferenceWorkerError("Remote result event has no success flag.")
    return event
