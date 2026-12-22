"""Child-process runtime for CrispASR 0.8.60."""
import ctypes as C
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryFile

from ...asr_assets import BUNDLED, COHERE_LANGUAGES, WHISPER_LABEL

RATE = 16000


def devices(crisp):
    """Query the device registry of the shipped GGML, independent of torch."""
    from crispasr._binding import _find_lib
    path = Path(_find_lib())
    # Loading CrispASR registers the backends linked into this wheel.
    crisp.Session.available_backends()
    try:
        lib = C.CDLL(str(path.with_name(path.name.replace("crispasr", "ggml"))))
    except OSError:
        lib = C.CDLL(str(path))  # statically linked GGML on some platforms
    lib.ggml_backend_dev_count.restype = C.c_size_t
    get = lib.ggml_backend_dev_get
    get.argtypes, get.restype = [C.c_size_t], C.c_void_p
    try:
        base = C.CDLL(str(path.with_name(path.name.replace("crispasr", "ggml-base"))))
    except OSError:
        base = lib
    name = base.ggml_backend_dev_name
    name.argtypes, name.restype = [C.c_void_p], C.c_char_p
    memory = base.ggml_backend_dev_memory
    memory.argtypes = [C.c_void_p, C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)]
    memory.restype = None
    for i in range(lib.ggml_backend_dev_count()):
        handle = get(i)
        label = name(handle).decode().lower()
        free, total = C.c_size_t(), C.c_size_t()
        memory(handle, C.byref(free), C.byref(total))
        for kind in ("cuda", "vulkan", "metal"):
            if label.startswith(kind) or (kind == "metal" and label.startswith("mtl")):
                yield kind, free.value


def select_device(crisp, requested, size, log):
    import psutil
    ram = psutil.virtual_memory().available
    log(f"Available RAM: {ram // 2**20} MiB, weights: {size // 2**20} MiB")
    if ram < 2 * size:
        log("Low free RAM relative to model size. Loading may require paging.")
    if requested == "cpu":
        return "cpu"
    try:
        available = dict(devices(crisp))
    except (OSError, AttributeError) as exc:
        log(f"GGML device query failed: {exc}")
        available = {}
    for kind in ("cuda", "metal", "vulkan"):
        if kind in available and requested in ("auto", kind):
            free = available[kind]
            log(f"{kind}: {free // 2**20} MiB free")
            if not free or free >= size + 512 * 2**20:
                return kind
    if requested != "auto":
        raise RuntimeError(f"Requested CrispASR device unavailable or insufficient VRAM: {requested}")
    if available:
        log("No suitable GPU with sufficient memory, using CPU")
    return "cpu"


@contextmanager
def native_diagnostics(log):
    """Read the actual Cohere backend from its model-open diagnostic."""
    try:
        saved = os.dup(2)
    except OSError:  # no stderr in a windowed frozen process
        saved = None
    with TemporaryFile() as output:
        try:
            os.dup2(output.fileno(), 2)
            yield
        finally:
            if saved is not None:
                os.dup2(saved, 2)
                os.close(saved)
            else:
                os.close(2)
            output.seek(0)
            for raw in output:
                line = raw.decode(errors="replace").strip()
                if line and not line.startswith("repack:"):
                    log(line)


def windows(source, seconds=180):
    """Bound memory, with long native calls and disjoint cuts at low energy."""
    import numpy as np
    if source.samplerate != RATE or source.channels != 1:
        raise ValueError("Expected 16 kHz mono audio after conversion")
    if not len(source):
        raise ValueError("Empty audio")
    while source.tell() < len(source):
        start = source.tell()
        pcm = source.read(seconds * RATE, dtype="float32")
        if source.tell() < len(source):
            blocks = pcm[-5 * RATE:].reshape(-1, 1600)
            cut = len(pcm) - 5 * RATE + 1600 * int(np.argmin((blocks ** 2).mean(axis=1))) + 800
            source.seek(start + cut)
            pcm = pcm[:cut]
        yield start / RATE, pcm


def segments(text, words, offset, language):
    """Restore exact spaces/punctuation before handing words to SentenceX."""
    from ...inference import TranscriptionSegment
    from ..local_nemotron.segmentation import WordSpans
    if not text.strip():
        return
    timed = []
    cursor = 0
    # Native word alignment can attach French punctuation to a word while
    # the transcript separates it with a space (including a narrow NBSP).
    # Match non-whitespace characters and map back to the untouched transcript.
    positions = [i for i, char in enumerate(text) if not char.isspace()]
    compact_text = "".join(text[i] for i in positions)
    compact_cursor = 0
    for word in words:
        token = word.text.strip()
        if not token:
            continue
        if word.start is None or word.end is None or not 0 <= word.start <= word.end:
            raise ValueError("CrispASR returned missing or invalid word timestamps")
        compact_token = "".join(char for char in token if not char.isspace())
        pos = compact_text.find(compact_token, compact_cursor)
        if pos < 0:
            raise ValueError("CrispASR word alignment does not match the transcript")
        original_pos = positions[pos]
        if any(c.isalnum() for c in text[cursor:original_pos]):
            raise ValueError("CrispASR word alignment does not match the transcript")
        compact_cursor = pos + len(compact_token)
        end = positions[compact_cursor - 1] + 1
        timed.append(dict(word=text[cursor:end], start=offset + word.start,
                          end=offset + word.end, prob=None))
        cursor = end
    if not timed or any(c.isalnum() for c in text[cursor:]):
        raise ValueError("Missing native word alignment for recognized speech")
    timed[-1]["word"] += text[cursor:]
    segment = TranscriptionSegment.from_mapping(dict(
        start=timed[0]["start"], end=timed[-1]["end"], text=text, words=timed))
    spans = WordSpans.from_segment(segment)
    for part in spans.sentences(language) if spans else [segment]:
        yield dict(start=part.start, end=part.end, text=part.text,
                   words=[dict(word=w.word, start=w.start, end=w.end, prob=None) for w in part.words])


def configure(session, path, args):
    language = args.get("language")
    if session.backend == "cohere_v2":
        if args.get("multilingual") or language not in (None, "auto", *COHERE_LANGUAGES):
            raise ValueError(f"Unsupported Cohere language. Select {WHISPER_LABEL}.")
        session.set_beam_size(1 if path.name == BUNDLED["fast"].filename else 5)
        session.set_transcript_mode("verbatim" if args.get("include_disfluencies") else "clean")
    session.set_word_timestamps(True)
