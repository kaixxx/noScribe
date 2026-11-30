"""Load user configuration from config.yml without losing hand-edited settings."""

from codecs import BOM_UTF8
from dataclasses import dataclass
import locale
import os
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ConfigLoadResult:
    """Result of loading the user's YAML configuration file."""

    config: dict
    error: str | None = None
    backup_path: Path | None = None


def _backup_broken_config(path: Path) -> Path | None:
    """Rename an unreadable config file so the user's edits are preserved."""
    candidate = path.with_name(f"{path.name}.broken")
    suffix = 1
    try:
        while candidate.exists() or candidate.is_symlink():
            candidate = path.with_name(f"{path.name}.broken.{suffix}")
            suffix += 1
        os.replace(path, candidate)
        return candidate
    except OSError:
        return None


def _format_yaml_error(error: yaml.YAMLError) -> str:
    """Format a PyYAML error with 1-based line and column coordinates."""
    detail = getattr(error, "problem", None) or str(error)
    mark = getattr(error, "problem_mark", None)
    context_mark = getattr(error, "context_mark", None)
    if mark is None:
        return str(error)
    location = f"line {mark.line + 1}, column {mark.column + 1}"
    if context_mark is not None and (
        context_mark.line,
        context_mark.column,
    ) != (mark.line, mark.column):
        location = (
            f"line {context_mark.line + 1}, column {context_mark.column + 1} "
            f"(to line {mark.line + 1}, column {mark.column + 1})"
        )
    return f"{detail} at {location}"


def _broken_config_result(path: Path, reason: str) -> ConfigLoadResult:
    """Back up a broken config file and return defaults with a clear warning."""
    backup_path = _backup_broken_config(path)
    if backup_path is not None:
        message = (
            f"Could not load {path.name} ({reason}). "
            f"Backed up the unreadable file to {backup_path.name} "
            "and started with default settings."
        )
    else:
        message = (
            f"Could not load {path.name} ({reason}) and could not back it up. "
            "Started with default settings without overwriting the file."
        )
    return ConfigLoadResult(config={}, error=message, backup_path=backup_path)


def load_config(config_file: str | Path) -> ConfigLoadResult:
    """Load config.yml, backing up unreadable or non-mapping files on error."""
    path = Path(config_file)
    try:
        raw = path.read_bytes()
        try:
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            if raw.startswith(BOM_UTF8):
                raise
            # Older releases opened configs using the system's text encoding.
            content = raw.decode(locale.getencoding())
        loaded = yaml.safe_load(content)
    except FileNotFoundError:
        return ConfigLoadResult(config={})
    except yaml.YAMLError as error:
        return _broken_config_result(path, _format_yaml_error(error))
    except (OSError, ValueError) as error:
        return _broken_config_result(path, str(error))

    if loaded is None:
        return ConfigLoadResult(config={})
    if not isinstance(loaded, dict):
        return _broken_config_result(
            path,
            f"expected a YAML mapping, got {type(loaded).__name__}",
        )
    return ConfigLoadResult(config=loaded)
