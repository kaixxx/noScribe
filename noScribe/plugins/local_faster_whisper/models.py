"""Offline validation of self-contained CTranslate2 Whisper exports."""
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def is_model_directory(path):
    """Check CTranslate2's length-prefixed spec before accepting a model.bin."""
    weights = path / "model.bin"
    if not weights.is_file():
        return False
    with weights.open("rb") as stream:
        header = stream.read(18)
    if header[4:] != b"\x0c\x00WhisperSpec\x00":
        return False
    # Without tokenizer.json faster-whisper may try Hugging Face even with
    # local_files_only=True. A complete local model must be self-contained.
    if not (path / "tokenizer.json").is_file() or not any(
            (path / name).is_file() for name in ("vocabulary.json", "vocabulary.txt")):
        logger.warning("Missing local tokenizer or vocabulary in %s", path)
        return False
    with (path / "config.json").open(encoding="utf-8") as stream:
        return isinstance(json.load(stream), dict)


def engine(path):
    path = Path(path)
    try:
        return 'faster-whisper' if path.is_dir() and is_model_directory(path) else None
    except (OSError, RuntimeError, ValueError) as error:
        logger.warning('Cannot inspect %s: %s', path, error)
        return None
