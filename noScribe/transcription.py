"""Shared desktop and server catalogue. The historical plugin ID stays stable."""
import logging
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .asr_assets import BUNDLED, ROOT, WHISPER, WHISPER_LABEL

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WhisperModel:
    name: str
    path: Path


@lru_cache(maxsize=256)
def _probe(path, modified, size):
    # Only read format metadata here. Model loads and inference belong in the worker.
    import crispasr
    if path.suffix.lower() == ".bin":
        with path.open("rb") as stream:
            header = stream.read(48)
        if len(header) != 48 or header[:4] != b"lmgg":
            return None
        vocab, context = struct.unpack_from("<ii", header, 4)
        if vocab <= 0 or context <= 0:
            return None
        backend = "whisper"
    else:
        backend = crispasr.detect_backend_from_gguf(str(path))
    if backend and backend in crispasr.Session.available_backends():
        # 0.8.60 exposes verbs, but no universal 'asr' flag.
        caps = set(crispasr.backend_capabilities(backend))
        other = {"tts", "piano", "pitch", "beats", "chords", "tab", "separate", "s2s"}
        if not caps.intersection(other) and backend not in {
                "m2m100", "m2m100-wmt21", "madlad", "marian", "rvc-svc", "moss-diarize"}:
            return backend
    return None


def engine(path):
    path = Path(path)
    try:
        if not path.is_file():
            return None
        stat = path.stat()
        return _probe(path, stat.st_mtime_ns, stat.st_size)
    except (OSError, RuntimeError, ValueError) as error:
        logger.warning("Cannot inspect %s: %s", path, error)
        return None


def discover(directory):
    if not directory or not directory.is_dir():
        return
    for entry in sorted(directory.iterdir(), key=lambda p: p.name.casefold()):
        if entry.is_dir() and entry.name == "vad":
            continue
        candidates = entry.iterdir() if entry.is_dir() else [entry]
        for path in sorted(candidates):
            if not path.is_file() or path.suffix.lower() not in {".gguf", ".bin"}:
                continue
            name = entry.name if entry.is_dir() else path.stem
            if name in BUNDLED and path.name != BUNDLED[name].filename:
                continue
            if ":" in name or not engine(path):
                logger.warning("Ignoring unsupported model %s", path)
                continue
            if path.name == WHISPER.filename:
                name = WHISPER_LABEL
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
