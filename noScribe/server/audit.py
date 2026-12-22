"""Structured operational diagnostics with an explicit data allowlist."""
import json
import logging
import re
import traceback
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOGGER = logging.getLogger("noscribe.server.audit")


class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            **record.audit,
        }, ensure_ascii=False)


def configure_logging(config):
    """Own only this logger, keeping third-party messages out of the audit file."""
    for handler in list(LOGGER.handlers):
        LOGGER.removeHandler(handler)
        handler.close()
    config.log_file.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(config.log_file, maxBytes=config.log_max_bytes,
                                 backupCount=config.log_backup_count, encoding="utf-8")
    handler.setFormatter(JsonFormatter())
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    return handler


def write(event, **fields):
    level = logging.ERROR if event.endswith("_failed") else (
        logging.WARNING if event in {"worker_timeout", "client_timeout", "job_timeout",
                                     "worker_recovery", "cpu_retry"} else logging.INFO)
    LOGGER.log(level, event, extra={"audit": {"event": event, **fields}})


def code_file(path):
    name = Path(path.replace("\\", "/")).name
    return name if re.fullmatch(r"[A-Za-z0-9_]+\.py", name) else "native"


def identity(request, config):
    if not config.log_user_header:
        return "unknown"
    value = request.headers.get(config.log_user_header, "")
    return value if re.fullmatch(r"[A-Za-z0-9._@+\-]{1,128}", value) else "unknown"


def file_type(filename):
    suffix = Path(filename).suffix.lower()
    return suffix if suffix in {".flac", ".opus", ".wav", ".mp3", ".mp4", ".m4a",
                               ".ogg", ".webm", ".mpeg", ".mpga", ".openai"} else "other"


def task_details(tasks):
    result = []
    for task in tasks:
        model = task.model if task.model in {
            "local-crispasr/fast", "local-crispasr/precise",
            "local-crispasr/Whisper - more languages",
            "local-nemotron/default", "local-pyannote/default",
        } else "custom"
        options = {}
        for key in ("multilingual", "include_disfluencies"):
            if type(task.options.get(key)) is bool:
                options[key] = task.options[key]
        language = task.options.get("language")
        if isinstance(language, str) and re.fullmatch(r"auto|[a-z]{2}", language):
            options["language"] = language
        speakers = task.options.get("num_speakers")
        if type(speakers) is int and 0 < speakers <= 100:
            options["num_speakers"] = speakers
        result.append(dict(operation=task.operation, model=model, options=options))
    return result


def configured_workers(registry):
    """Record only reproducibility settings from known, locally configured plugins."""
    result = {}
    for plugin_id in ("local-crispasr", "local-faster-whisper", "local-pyannote", "local-nemotron"):
        try:
            settings = registry.get(plugin_id).settings
        except ValueError:
            continue
        values = {}
        device = getattr(settings, "device", None)
        if device in {"auto", "cpu", "cuda", "metal", "vulkan", "mps"}:
            values["device"] = device
        threads = getattr(settings, "cpu_threads", None)
        if type(threads) is int and threads > 0:
            values["cpu_threads"] = threads
        threshold = getattr(settings, "vad_threshold", None)
        if type(threshold) in (int, float) and 0 <= threshold <= 1:
            values["vad_threshold"] = threshold
        markers = getattr(settings, "mark_chunk_boundaries", None)
        if type(markers) is bool:
            values["mark_chunk_boundaries"] = markers
        result[plugin_id] = values
    return result


def failure(error, _depth=0):
    """Keep code locations and typed metadata, excluding messages and source lines."""
    from ..worker_errors import WorkerError, WorkerRetryError
    result = {"exception_type": type(error).__name__,
              "frames": [dict(file=code_file(f.filename), line=f.lineno, function=f.name)
                         for f in traceback.extract_tb(error.__traceback__)[-20:]]}
    for name in ("errno", "winerror"):
        value = getattr(error, name, None)
        if type(value) is int:
            result[name] = value
    if _depth < 3:
        if isinstance(error, WorkerRetryError):
            result["gpu"] = failure(error.gpu_error, _depth + 1)
            result["cpu"] = failure(error.cpu_error, _depth + 1)
        cause = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
        if cause is not None:
            result["cause"] = failure(cause, _depth + 1)
    if isinstance(error, WorkerError):
        for name in ("exception_type", "stage", "device", "classification"):
            value = getattr(error, name, None)
            if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.\-]{1,128}", value):
                result[name] = value
        if type(error.exitcode) is int:
            result["exitcode"] = error.exitcode
        result["worker_frames"] = [
            dict(file=code_file(path), line=int(line), function=function)
            for path, line, function in re.findall(
                r'File "([^"\n]+)", line (\d+), in ([A-Za-z0-9_<>.]+)', error.trace or "")[-20:]
        ]
    return result
