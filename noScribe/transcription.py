"""Shared model catalogue; each plugin owns validation of its model format."""
import logging
from dataclasses import dataclass
from pathlib import Path

from .asr_assets import BUNDLED, ROOT, WHISPER, WHISPER_MODEL_ID

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WhisperModel:
    name: str
    path: Path


def engine(path):
    path = Path(path)
    if path.is_dir():
        from .plugins.local_faster_whisper.models import engine as detect
    else:
        from .plugins.local_crispasr.models import engine as detect
    return detect(path)


def discover(directory):
    if not directory or not directory.is_dir():
        return
    for entry in sorted(directory.iterdir(), key=lambda p: p.name.casefold()):
        if entry.is_dir() and entry.name == "vad":
            continue
        if (entry.is_dir() and entry.name not in BUNDLED and entry.name != WHISPER_MODEL_ID
                and ":" not in entry.name and engine(entry) == "faster-whisper"):
            yield WhisperModel(entry.name, entry.resolve())
            continue
        candidates = entry.iterdir() if entry.is_dir() else [entry]
        for path in sorted(candidates):
            if not path.is_file() or path.suffix.lower() not in {".gguf", ".bin"}:
                continue
            name = entry.name if entry.is_dir() else path.stem
            if name in BUNDLED and path.name != BUNDLED[name].filename:
                continue
            if name == WHISPER_MODEL_ID and path.name != WHISPER.filename:
                continue
            if ":" in name or not engine(path):
                logger.warning("Ignoring unsupported model %s", path)
                continue
            if path.name == WHISPER.filename:
                name = WHISPER_MODEL_ID
            yield WhisperModel(name, path.resolve())
            break


class WhisperModelManager:
    def __init__(self, path_user_dir=None):
        self.models = {}
        for directory in (ROOT, path_user_dir):
            for model in discover(directory):
                self.models.setdefault(model.name, model)

    def get_installed_models(self):
        return self.models
