"""Configuration for the standalone noScribe inference server."""

from __future__ import annotations

import ipaddress
import math
import re
import tempfile
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping

import yaml


OPENAI_RESPONSE_FORMATS = frozenset({"json", "text", "srt", "vtt"})


def transcription_language(value: str) -> str | None:
    if not isinstance(value, str) or not re.fullmatch(r"auto|[a-z]{2}", value, re.ASCII | re.IGNORECASE):
        raise ValueError("Language must be 'auto' or a two-letter ISO 639-1 code.")
    return None if value.casefold() == "auto" else value.lower()


@dataclass(frozen=True)
class OpenAITranscriptionConfig:
    model: str = "local-crispasr/precise"
    language: str = "auto"
    include_disfluencies: bool = False
    response_format: str = "json"
    max_upload_bytes: int = 25 * 1024 * 1024
    max_pending_requests: int = 2

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip() or ":" in self.model:
            raise ValueError("openai_transcription.model must be a server model ID.")
        transcription_language(self.language)
        if not isinstance(self.include_disfluencies, bool):
            raise ValueError("openai_transcription.include_disfluencies must be a boolean.")
        if not isinstance(self.response_format, str) or self.response_format not in OPENAI_RESPONSE_FORMATS:
            raise ValueError("openai_transcription.response_format must be json, text, srt or vtt.")
        for name in ("max_upload_bytes", "max_pending_requests"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"openai_transcription.{name} must be a positive integer.")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "OpenAITranscriptionConfig":
        if not isinstance(value, Mapping) or set(value) - {item.name for item in fields(cls)}:
            raise ValueError("Invalid openai_transcription configuration fields.")
        return cls(**dict(value))


@dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8766
    max_queued_jobs: int = 50
    max_upload_bytes: int = 1024 * 1024 * 1024
    max_audio_hours: float = 24.0
    reservation_ttl_seconds: float = 300.0
    upload_ready_ttl_seconds: float = 30.0
    terminal_job_ttl_seconds: float = 60.0
    upload_timeout_seconds: float = 3600.0
    job_timeout_seconds: float = 24 * 3600.0
    worker_idle_timeout_seconds: float = 900.0
    client_idle_timeout_seconds: float = 120.0
    log_file: Path = Path("logs/noscribe-server.log")
    log_max_bytes: int = 10 * 1024 * 1024
    log_backup_count: int = 4
    log_user_header: str | None = None
    whisper_models_dir: Path = Path("models")
    plugin_settings_dir: Path | None = None
    runtime_dir: Path = Path(tempfile.gettempdir()) / "noscribe-server"
    require_tmpfs: bool = False
    openai_transcription: OpenAITranscriptionConfig = OpenAITranscriptionConfig()

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or not self.host:
            raise ValueError("Server host must be a non-empty string.")
        if not isinstance(self.require_tmpfs, bool):
            raise ValueError("require_tmpfs must be a boolean.")
        for name in (
            "port",
            "max_queued_jobs",
            "max_upload_bytes",
            "log_max_bytes",
            "log_backup_count",
        ):
            if isinstance(getattr(self, name), bool) or not isinstance(
                getattr(self, name), int
            ):
                raise ValueError(f"{name} must be an integer.")
        for name in (
            "max_audio_hours",
            "reservation_ttl_seconds",
            "upload_ready_ttl_seconds",
            "terminal_job_ttl_seconds",
            "upload_timeout_seconds",
            "job_timeout_seconds",
            "worker_idle_timeout_seconds",
            "client_idle_timeout_seconds",
        ):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value)):
                raise ValueError(f"{name} must be a number.")
        try:
            is_loopback = ipaddress.ip_address(self.host).is_loopback
        except ValueError:
            is_loopback = self.host.casefold() == "localhost"
        if not is_loopback:
            raise ValueError("The noScribe server must listen on a loopback address.")
        if not 1 <= self.port <= 65535:
            raise ValueError("Server port must be between 1 and 65535.")
        if self.max_queued_jobs < 0:
            raise ValueError("max_queued_jobs must not be negative.")
        if self.log_max_bytes < 1024 or not 1 <= self.log_backup_count <= 100:
            raise ValueError("Logging needs at least 1024 bytes and 1 to 100 backups.")
        if self.log_user_header is not None and (
                not isinstance(self.log_user_header, str)
                or not re.fullmatch(r"[A-Za-z0-9-]{1,128}", self.log_user_header)
                or re.search(r"authorization|cookie|token|key", self.log_user_header.lower())):
            raise ValueError("log_user_header must name a dedicated identity header.")
        object.__setattr__(self, "log_file", Path(self.log_file))
        if self.max_upload_bytes <= 0 or self.max_audio_hours <= 0:
            raise ValueError("Audio limits must be positive.")
        for name in (
            "reservation_ttl_seconds",
            "upload_ready_ttl_seconds",
            "terminal_job_ttl_seconds",
            "upload_timeout_seconds",
            "job_timeout_seconds",
            "worker_idle_timeout_seconds",
            "client_idle_timeout_seconds",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")
        object.__setattr__(self, "runtime_dir", Path(self.runtime_dir))
        object.__setattr__(self, "whisper_models_dir", Path(self.whisper_models_dir))
        if self.plugin_settings_dir is not None:
            object.__setattr__(self, "plugin_settings_dir", Path(self.plugin_settings_dir))

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ServerConfig":
        if not isinstance(value, Mapping):
            raise ValueError("Server configuration must be a YAML mapping.")
        known = {item.name for item in fields(cls)}
        unknown = set(value) - known
        if unknown:
            raise ValueError(
                f"Unknown server configuration fields: {', '.join(sorted(unknown))}"
            )
        options = dict(value)
        if "openai_transcription" in options:
            options["openai_transcription"] = OpenAITranscriptionConfig.from_mapping(
                options["openai_transcription"]
            )
        return cls(**options)


def load_server_config(path: Path) -> ServerConfig:
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    value = dict(value or {}) if isinstance(value, Mapping) or value is None else value
    if isinstance(value, dict):
        logfile = Path(value.get("log_file", "logs/noscribe-server.log"))
        value["log_file"] = logfile if logfile.is_absolute() else path.resolve().parent / logfile
        directory = Path(value.get("plugin_settings_dir") or "plugin-settings")
        value["plugin_settings_dir"] = directory if directory.is_absolute() else path.resolve().parent / directory
    return ServerConfig.from_mapping(value)
