"""Measure repeatability of native word times on a short, clean 16 kHz WAV."""
import argparse
import statistics
import time
from pathlib import Path

import crispasr
import numpy as np
import soundfile

from noScribe.asr_assets import BUNDLED, ROOT
from noScribe.plugins.local_crispasr.runtime import RATE, configure, select_device


def benchmark(wav, preset, requested, threads):
    samples, rate = soundfile.read(wav, dtype="float32")
    if rate != RATE or samples.ndim != 1 or not 0 < len(samples) <= RATE * 30:
        raise ValueError("Provide up to 30 seconds of mono 16 kHz speech.")
    pcm = np.tile(samples, 4)
    path = ROOT / preset / BUNDLED[preset].filename
    device = select_device(crispasr, requested, path.stat().st_size, print)
    crispasr.set_gpu_backend(device)
    start = time.perf_counter()
    with crispasr.Session(str(path), n_threads=threads, verbosity=1, use_gpu=device != "cpu") as model:
        configure(model, path, dict(include_disfluencies=True))
        result = model.transcribe(pcm, language="auto")
        elapsed = time.perf_counter() - start
    words = [word for segment in result for word in segment.words]
    print(f"{preset} {device}, {elapsed:.2f} s for {len(pcm) / RATE:.2f} s, {len(words)} words")
    count = len(words) // 4
    if not count or len(words) % 4 or any(
            word.text != words[i % count].text for i, word in enumerate(words)):
        print("Repetitions decoded differently. No timing comparison possible.")
        return
    errors = [
        abs(getattr(word, field) - getattr(words[i % count], field) - (i // count) * len(samples) / RATE)
        for i, word in enumerate(words) if i >= count for field in ("start", "end")
    ]
    print(f"Absolute shift error, mean {statistics.mean(errors)*1000:.1f} ms, max {max(errors)*1000:.1f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--model", default="fast", choices=("fast", "precise"))
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "metal", "vulkan"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    benchmark(args.wav, args.model, args.device, args.threads)
