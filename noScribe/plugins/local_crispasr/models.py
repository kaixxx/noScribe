"""Metadata-only discovery for formats supported by the installed CrispASR build."""
import logging
import struct
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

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
        logger.warning('Cannot inspect %s: %s', path, error)
        return None
