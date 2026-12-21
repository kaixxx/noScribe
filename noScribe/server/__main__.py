"""Command-line entry point for the standalone noScribe server."""

from __future__ import annotations

import argparse
import os
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import uvicorn

from .api import create_app
from .config import load_server_config
from .processor import RegistryWorkflowProcessor, create_server_registry
from . import audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("noscribe-server.yml"),
        help="Path to the server YAML configuration.",
    )
    args = parser.parse_args()
    config = load_server_config(args.config)
    os.umask(0o077)
    log_handler = audit.configure_logging(config)
    versions = {"python": platform.python_version(), "system": platform.system(),
                "architecture": platform.machine()}
    for package in ("crispasr", "faster-whisper", "ctranslate2", "torch", "transformers",
                    "pyannote.audio", "numpy", "av", "fastapi", "uvicorn"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    audit.write("server_starting", port=config.port, job_timeout_seconds=config.job_timeout_seconds,
                worker_idle_timeout_seconds=config.worker_idle_timeout_seconds,
                client_idle_timeout_seconds=config.client_idle_timeout_seconds,
                versions=versions)
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ImportError, OSError, ValueError):
        pass
    processor = None
    try:
        registry = create_server_registry(config)
        audit.write("worker_configuration", workers=audit.configured_workers(registry))
        processor = RegistryWorkflowProcessor(
            registry, max_audio_seconds=config.max_audio_hours * 3600)
        app = create_app(config, processor)
        audit.write("server_ready")
        uvicorn.run(app, host=config.host, port=config.port, access_log=False)
    except Exception as error:
        audit.write("server_failed", **audit.failure(error))
        raise
    finally:
        try:
            if processor is not None:
                processor.close()
        finally:
            audit.write("server_stopped")
            audit.LOGGER.removeHandler(log_handler)
            log_handler.close()


if __name__ == "__main__":
    main()
