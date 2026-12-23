"""CrisperWhisper 2.0 against the same yardsticks as the Voxtral builds.

`nyralabs/CrisperWhisper2.0_<size>` is a Whisper fine-tune with two output
styles: "verbatim" (every filler, repetition, cut-off and vocal sound, as
`[um]`-style tags and `th-` fragments) and "intended" (the cleaned text).
The weights and every transcript they produce are under a non-commercial
research licence; the inference code is MIT.

Scored with the *identical* normalisation and edit distance as
docs/scripts/wer.py. Needs its own venv -- `crisperwhisper[transformers]`
brings a newer torch than the pinned stack:

    python3.12 -m venv benchmarks-local/crisper-venv
    benchmarks-local/crisper-venv/bin/pip install \
        "crisperwhisper[transformers]>=2.1.0" soundfile datasets

    python docs/scripts/engines/crisperwhisper_wer.py ref <reference.txt> <audio.wav> [arm]
    python docs/scripts/engines/crisperwhisper_wer.py fleurs <n_samples> [arm]

arm: "<mode>[@<size>]", mode "intended" (default) or "verbatim", size
"large" (default), "medium", "turbo", "small".
"""
import os, pathlib, re, sys, time

import numpy as np
import soundfile as sf
import torch

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

# Reuse norm/wer/OVERLAP from wer.py verbatim -- the metric must not drift.
_src = open(REPO / "docs/scripts/wer.py", encoding="utf-8").read()
_src = _src.split("def main()")[0].replace(
    "import mlx.core as mx", "").replace(
    "from noScribe.voxtral_engine import _Voxtral", "")
_ns = {"__file__": str(REPO / "docs/scripts/wer.py")}
exec(_src, _ns)
norm, wer, OVERLAP = _ns["norm"], _ns["wer"], _ns["OVERLAP"]

DEVICE = os.environ.get("CW_DEVICE") or (
    "mps" if torch.backends.mps.is_available() else "cpu")
OUT = pathlib.Path(os.environ.get("CW_OUT", "/tmp"))
# Verbatim mode marks fillers and vocal sounds as bracketed tags. They are not
# words of the reference, so they come off before scoring and are counted
# instead -- output cleanup, not a change to norm().
TAG = re.compile(r"\[([^\]]{1,30})\]")
# A cut-off word ends in a hyphen ("th-"); norm() would turn it into a stray
# word. Counted, then dropped, for the same reason.
CUTOFF = re.compile(r"(?<![\w-])\w+-(?=\s|$|[,.;:!?])")


def parse_arm(arm):
    mode, _, size = arm.partition("@")
    return mode or "intended", size or "large"


def load(size):
    from crisperwhisper import CrisperWhisperModel
    return CrisperWhisperModel(size, backend="transformers", device=DEVICE)


def transcribe(model, audio, sr, mode):
    res = model.transcribe(audio, sr=sr, language="de", mode=mode)
    raw = res.text
    tags = TAG.findall(raw)
    cutoffs = CUTOFF.findall(raw)
    text = CUTOFF.sub(" ", TAG.sub(" ", raw))
    return re.sub(r"\s+", " ", text).strip(), raw, tags, cutoffs


def score_reference(ref_path, wav_path, arm):
    mode, size = parse_arm(arm)
    raw_ref = open(ref_path, encoding="utf-8").read()
    overlap_words = norm(" ".join(OVERLAP.findall(raw_ref)))
    ref = norm(OVERLAP.sub(" ", raw_ref))
    ref_chars = "".join(ref)
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    dur = len(audio) / sr

    model = load(size)
    t0 = time.time()
    text, rawtext, tags, cutoffs = transcribe(model, audio, sr, mode)
    el = time.time() - t0

    hyp = norm(text)
    err, sub, dele, ins = wer(ref, hyp)
    cer = wer(ref_chars, "".join(hyp))[0] / max(1, len(ref_chars))
    got = sum(1 for w in overlap_words if w in hyp) if overlap_words else 0
    commas = text.count(",") / max(1, len(text.split())) * 100

    name = f"crisperwhisper-{size} ({mode})"
    print(f"# {pathlib.Path(wav_path).name} on {DEVICE}: reference {len(ref)} "
          f"words / {len(ref_chars)} chars (+{len(overlap_words)} overlapping), "
          f"{dur:.0f}s")
    print(f"{'Build':34s} {'WER':>7s} {'CER':>7s} {'Sub':>5s} {'Del':>5s} "
          f"{'Ins':>5s} {'Speed':>7s} {'Kommas':>7s}  Overlap")
    print(f"{name:34s} {err/len(ref)*100:6.2f}% "
          f"{cer*100:6.2f}% {sub:5d} {dele:5d} {ins:5d} {dur/el:6.2f}x "
          f"{commas:6.2f}  {got}/{len(overlap_words)}")
    counts = {}
    for t in tags:
        counts[t.lower()] = counts.get(t.lower(), 0) + 1
    print(f"# tags {len(tags)}: {dict(sorted(counts.items(), key=lambda kv: -kv[1]))}")
    print(f"# cut-offs {len(cutoffs)}: {cutoffs[:20]}")
    stem = pathlib.Path(wav_path).stem
    tag = f"{size}_{mode}"
    (OUT / f"crisper_{stem}_{tag}.txt").write_text(text, encoding="utf-8")
    (OUT / f"crisper_{stem}_{tag}_raw.txt").write_text(rawtext, encoding="utf-8")
    print(f"# transcript -> {OUT}/crisper_{stem}_{tag}.txt (+ _raw.txt)")


def score_fleurs(n, arm):
    import io
    from datasets import load_dataset, Audio
    mode, size = parse_arm(arm)
    ds = load_dataset("google/fleurs", "de_de", split=f"test[:{n}]")
    # decode=False for the same reason as fleurs.py: torchcodec's bundled
    # ffmpeg bindings do not find Homebrew's libav*; the files are plain wav.
    ds = ds.cast_column("audio", Audio(decode=False))

    model = load(size)
    refw = errs = refc = cerr = 0
    secs = el = 0.0
    for row in ds:
        a = row["audio"]
        data = a["bytes"] if a.get("bytes") else open(a["path"], "rb").read()
        audio, sr = sf.read(io.BytesIO(data), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = np.ascontiguousarray(audio)
        secs += len(audio) / sr
        t0 = time.time()
        text = transcribe(model, audio, sr, mode)[0]
        el += time.time() - t0
        ref, hyp = norm(row["transcription"]), norm(text)
        errs += wer(ref, hyp)[0]
        refw += len(ref)
        rc = "".join(ref)
        cerr += wer(rc, "".join(hyp))[0]
        refc += len(rc)
    print(f"# FLEURS de_de test[:{n}] on {DEVICE} -- {refw} reference words, "
          f"{secs:.0f}s audio")
    print(f"{'Build':34s} {'WER':>7s} {'CER':>7s} {'Speed':>7s}")
    print(f"{'crisperwhisper-' + size + ' (' + mode + ')':34s} "
          f"{errs/refw*100:6.2f}% {cerr/refc*100:6.2f}% {secs/el:6.2f}x")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "ref":
        score_reference(sys.argv[2], sys.argv[3],
                        sys.argv[4] if len(sys.argv) > 4 else "intended")
    elif mode == "fleurs":
        score_fleurs(int(sys.argv[2]),
                     sys.argv[3] if len(sys.argv) > 3 else "intended")
    else:
        sys.exit(__doc__)
