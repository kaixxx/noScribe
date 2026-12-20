"""Remote backend adapter for the streaming noScribe HTTP API."""

from __future__ import annotations

import json
import math
import queue
import socket
import time
import threading
from dataclasses import replace
from pathlib import Path
from typing import Callable

import requests
from urllib3.exceptions import DecodeError, ProtocolError, ReadTimeoutError, SSLError

from ...inference import (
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
from ..remote_profiles import RemoteBackendProfile


NOSCRIBE_HTTP_DRIVER = "noscribe-http-v1"
_MODEL_TIMEOUT = (3.05, 10)
_REQUEST_TIMEOUT = (10, 960)
_STREAM_IDLE_TIMEOUT = 960
_LEASE_INTERVAL = 15
_CANCEL_TIMEOUT = (3.05, 5)
_QUEUE_POLL_INTERVAL = 0.5
_UPLOAD_CHUNK_SIZE = 64 * 1024


class _CancelableUpload:
    """File-like request body that observes cancellation between chunks."""

    def __init__(self, stream, cancel_event: threading.Event, on_read=lambda: None):
        self._stream = stream
        self._cancel_event = cancel_event
        self._on_read = on_read

    def read(self, size: int = -1):
        if self._cancel_event.is_set():
            raise InferenceCancelled("Inference canceled")
        if size < 0 or size > _UPLOAD_CHUNK_SIZE:
            size = _UPLOAD_CHUNK_SIZE
        data = self._stream.read(size)
        if data:
            self._on_read()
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
        self._models_lock = threading.Lock()
        self._models, server_version, features, self._lease_interval = self._fetch_models()
        self.supports_workflows = "queued_workflows" in features
        self.supports_opus_upload = OPUS_UPLOAD_FEATURE in features
        self.supports_client_lease = "client_lease" in features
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
            models, server_version, features, lease_interval = self._fetch_models()
        except Exception:
            # Keep the profile/session for retries, but do not offer stale
            # models or workflow capabilities while the server is unavailable.
            with self._models_lock:
                self._models = []
                self.supports_workflows = False
                self.supports_opus_upload = False
                self.supports_client_lease = False
                self.manifest = replace(self.manifest, capabilities=frozenset())
            raise
        capabilities = frozenset(
            capability for model in models for capability in model.capabilities
        )
        with self._models_lock:
            self._models = models
            self.supports_workflows = "queued_workflows" in features
            self.supports_opus_upload = OPUS_UPLOAD_FEATURE in features
            self.supports_client_lease = "client_lease" in features
            self._lease_interval = lease_interval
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

    def diarize(
        self,
        request,
        on_log=lambda _level, _message: None,
        on_progress=lambda _step, _percent: None,
        is_cancelled=lambda: False,
    ) -> DiarizationResult:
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
        job_id = job_token = None
        final_result = None
        try:
            response = self._session.post(
                f"{self.profile.url}/jobs",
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
            state = str(admission.get("state") or "")
            while state == "queued":
                if self._cancel_event.wait(_QUEUE_POLL_INTERVAL) or is_cancelled():
                    self.cancel()
                    raise InferenceCancelled("Inference canceled")
                status_response = self._session.get(
                    f"{self.profile.url}/jobs/{job_id}",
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
            transcription_segments = []
            transcription_info = None
            diarization = None
            final_result = None
            lines = self._audio_lines(path, content_type, job_id, job_token, is_cancelled)
            try:
                for line in lines:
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
                        break
            finally:
                lines.close()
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
            if job_id and job_token and final_result is None:
                try:
                    requests.delete(
                        f"{self.profile.url}/jobs/{job_id}",
                        headers=self._job_headers(job_token),
                        timeout=_CANCEL_TIMEOUT,
                    )
                except requests.RequestException:
                    pass

    def _audio_lines(self, path, content_type, job_id, job_token, is_cancelled):
        """Keep blocking HTTP reads off the workflow thread, including upload."""
        messages = queue.Queue(maxsize=32)
        stopped = threading.Event()
        end = object()
        active_socket = []
        last_upload_activity = [time.monotonic()]
        headers = {
            **self._job_headers(job_token),
            "Content-Type": content_type,
            "Content-Length": str(path.stat().st_size),
        }
        lease = self.supports_client_lease
        if lease:
            headers["X-noScribe-Client-Lease"] = "1"
        url = f"{self.profile.url}/jobs/{job_id}"

        def publish(value):
            while not stopped.is_set():
                try:
                    messages.put(value, timeout=0.1)
                    return
                except queue.Full:
                    continue

        def read():
            try:
                def upload_progress():
                    last_upload_activity[0] = time.monotonic()

                upload = _CancelableUpload(path.open("rb"), stopped, upload_progress)
                try:
                    with self._session.post(url + "/audio", headers=headers, data=upload,
                                            stream=True, timeout=_REQUEST_TIMEOUT) as response:
                        upload.close()
                        connection = getattr(response.raw, "connection", None)
                        active_socket.append(getattr(connection, "sock", None))
                        self._raise_for_status(response, "Remote audio upload failed")
                        for line in _iter_lines(response):
                            if stopped.is_set():
                                break
                            publish(line)
                finally:
                    upload.close()
            except Exception as error:
                publish(error)
            finally:
                publish(end)

        reader = threading.Thread(target=read, name="noscribe-http-reader", daemon=True)
        reader.start()
        deadline = time.monotonic() + _STREAM_IDLE_TIMEOUT
        next_lease = time.monotonic() + self._lease_interval
        try:
            while True:
                if self._cancel_event.is_set() or is_cancelled():
                    raise InferenceCancelled("Inference canceled")
                now = time.monotonic()
                if now >= max(deadline, last_upload_activity[0] + _STREAM_IDLE_TIMEOUT):
                    raise InferenceWorkerError("No remote inference events for "
                                               f"{_STREAM_IDLE_TIMEOUT} seconds.",
                                               user_message_id="err_remote_backend_timeout",
                                               user_message_params={"name": self.profile.name})
                if lease and now >= next_lease:
                    status = requests.get(url, headers=self._job_headers(job_token),
                                          timeout=_CANCEL_TIMEOUT)
                    self._raise_for_status(status, "Remote job heartbeat failed")
                    if status.json().get("state") in {"completed", "failed", "cancelled", "expired"}:
                        lease = False
                    next_lease = time.monotonic() + self._lease_interval
                try:
                    value = messages.get(timeout=min(0.1, self._lease_interval / 2) if lease else 0.1)
                except queue.Empty:
                    continue
                if value is end:
                    return
                if isinstance(value, Exception):
                    raise value
                if value:
                    deadline = time.monotonic() + _STREAM_IDLE_TIMEOUT
                yield value
        finally:
            stopped.set()
            # The reader owns its socket and response. Closing a response from
            # another thread may wait on the very read we are trying to cancel.
            if active_socket and active_socket[0] is not None and reader.is_alive():
                try:
                    active_socket[0].shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            reader.join(timeout=0.2)

    def cancel(self) -> None:
        self._cancel_event.set()

    def close(self) -> None:
        self.cancel()
        self._session.close()

    def _fetch_models(self) -> tuple[tuple[ModelDescriptor, ...], str, frozenset[str], float]:
        try:
            response = self._session.get(
                f"{self.profile.url}/models",
                headers=self._headers(),
                timeout=_MODEL_TIMEOUT,
            )
            if response.status_code == 404:
                raise self._incompatible_server(
                    "Model discovery returned HTTP 404. Check that the server "
                    "profile uses the native service URL ending in /noscribe."
                )
            self._raise_for_status(response, "Could not retrieve remote models")
            payload = response.json()
        except (requests.RequestException, ValueError) as error:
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
            raise self._incompatible_server(
                f"Remote server uses protocol {protocol_version!r}. "
                f"noScribe requires protocol {NOSCRIBE_HTTP_API_PROTOCOL_VERSION}."
            )
        raw_features = payload.get("features", [])
        if not isinstance(raw_features, list) or not all(
            isinstance(feature, str) for feature in raw_features
        ):
            raise self._incompatible_server("Remote server features must be a list of strings.")
        if "queued_workflows" not in raw_features:
            raise self._incompatible_server(
                "Remote server does not advertise queued jobs (queued_workflows)."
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
        lease_interval = payload.get("client_lease_interval_seconds", _LEASE_INTERVAL)
        if (isinstance(lease_interval, bool) or not isinstance(lease_interval, (float, int))
                or not math.isfinite(lease_interval) or lease_interval <= 0):
            raise self._incompatible_server("Invalid client lease interval.")
        return (
            tuple(models),
            str(payload.get("server_version") or "unknown"),
            frozenset(raw_features),
            min(float(lease_interval), _LEASE_INTERVAL),
        )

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
                user_message_id=("err_remote_backend_timeout"
                                 if event.get("error") in {"job_timeout", "worker_timeout", "client_timeout"}
                                 else "err_remote_backend_job"),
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

    def _incompatible_server(self, message: str) -> InferenceWorkerError:
        return InferenceWorkerError(
            message,
            user_message_id="err_remote_backend_protocol",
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
