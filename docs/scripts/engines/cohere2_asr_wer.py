"""Cohere Transcribe 2.0 against the same yardsticks as the Voxtral builds.

`CohereLabs/cohere-transcribe-2.0` (2B) and `-2.0-nano` (450M), Apache-2.0,
released 2026-12 as the successor of `cohere-transcribe-03-2026`
(`cohere_asr_wer.py`). A different architecture and processor
(`cohere_asr_v2`, transformers >= 5.27): the prompt is built by
`apply_transcription_request` from a language (or `None` to detect it) and a
transcript mode (`verbatim` keeps fillers and repetitions, `clean` drops
them), and a CTC head on the encoder times the words.

Scored with the *identical* normalisation and edit distance as
docs/scripts/wer.py. The project venv pins an older transformers, so put
5.27 in front of it rather than upgrading the venv:

    venv/bin/pip install --no-deps --target <dir> transformers==5.27.0
    PYTHONPATH=<dir> venv/bin/python3 docs/scripts/engines/cohere2_asr_wer.py ref <reference.txt> <audio.wav> [arm]
    PYTHONPATH=<dir> venv/bin/python3 docs/scripts/engines/cohere2_asr_wer.py fleurs <n_samples> [arm]
    PYTHONPATH=<dir> venv/bin/python3 docs/scripts/engines/cohere2_asr_wer.py times <audio.wav> [arm]
    PYTHONPATH=<dir> venv/bin/python3 docs/scripts/engines/cohere2_asr_wer.py silence [arm]

arm: "<mode>[@<size>][@<language>]" -- mode "clean" (default) or "verbatim",
size "2b" (default) or "nano", language "de" (default) or "auto".
`times` reports how many words the alignment heads time and whether the times
are sane; `silence` feeds 30 s of near-silence and low noise and prints
whatever the model writes for it (the predecessor invented a header).
"""
import json, pathlib, re, sys, time

import numpy as np
import soundfile as sf
import torch

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

# Reuse norm/wer/OVERLAP from wer.py verbatim -- the metric must not drift.
_src = open(REPO / "docs/scripts/wer.py", encoding="utf-8").read()
_src = _src.split("def main()")[0].replace(
    "from noScribe.voxtral_engine import _Voxtral", "")
_ns = {"__file__": str(REPO / "docs/scripts/wer.py")}
exec(_src, _ns)
norm, wer, OVERLAP = _ns["norm"], _ns["wer"], _ns["OVERLAP"]

MODELS = {"2b": "CohereLabs/cohere-transcribe-2.0",
          "nano": "CohereLabs/cohere-transcribe-2.0-nano"}
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
# The predecessor opened every file with "Input transcript corrected:". Not
# stripped here: counted, so a returning artefact shows up in the result.
HEADER = re.compile(r"Input transcript", re.I)


def parse_arm(arm):
    parts = (arm or "clean").split("@")
    mode = parts[0] or "clean"
    size = parts[1] if len(parts) > 1 else "2b"
    lang = parts[2] if len(parts) > 2 else "de"
    if mode not in ("clean", "verbatim") or size not in MODELS:
        sys.exit(__doc__)
    return mode, size, (None if lang == "auto" else lang), f"{size}, {mode}, {lang}"


def load(size):
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    proc = AutoProcessor.from_pretrained(MODELS[size])
    # transformers 5.27 turns hub kernels on by default and refuses to load
    # without the `kernels` package, a new dependency of it that the
    # --no-deps overlay leaves out. Off, as every other engine here ran.
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODELS[size], dtype=torch.bfloat16, use_kernels=False).to(DEVICE).eval()
    return proc, model


def transcribe(proc, model, audio, mode, lang, timestamps=False):
    """One text per audio; long audio is cut at quiet points by the processor
    (35 s windows) and joined again by `decode`."""
    inputs = proc.apply_transcription_request(
        audio, language=lang, transcript_mode=mode).to(model.device, dtype=model.dtype)
    chunk_index = inputs["audio_chunk_index"]
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=512, do_sample=False,
                             return_alignment_logits=timestamps)
    seqs = out.sequences if timestamps else out
    text = proc.decode(seqs, skip_special_tokens=True, audio_chunk_index=chunk_index)[0]
    if not timestamps:
        return text, None
    rows = proc.decode(seqs, skip_special_tokens=True)
    times = proc.align_word_timestamps(
        rows, out.alignment_logits, inputs["attention_mask"],
        language=lang, audio_chunk_index=chunk_index)
    return text, times[0]


def warm_up(proc, model, audio, sr, mode, lang):
    """MPS's first call compiles kernels; a cold speed is not a speed."""
    transcribe(proc, model, audio[: 10 * sr], mode, lang)


def score_reference(ref_path, wav_path, arm):
    mode, size, lang, label = parse_arm(arm)
    raw = open(ref_path, encoding="utf-8").read()
    overlap_words = norm(" ".join(OVERLAP.findall(raw)))
    ref = norm(OVERLAP.sub(" ", raw))
    ref_chars = "".join(ref)
    audio, sr = sf.read(wav_path, dtype="float32")
    dur = len(audio) / sr

    proc, model = load(size)
    warm_up(proc, model, audio, sr, mode, lang)
    t0 = time.time()
    text, _ = transcribe(proc, model, audio, mode, lang)
    el = time.time() - t0

    hyp = norm(text)
    err, sub, dele, ins = wer(ref, hyp)
    cer = wer(ref_chars, "".join(hyp))[0] / max(1, len(ref_chars))
    got = sum(1 for w in overlap_words if w in hyp) if overlap_words else 0
    commas = text.count(",") / max(1, len(text.split())) * 100

    print(f"# {pathlib.Path(wav_path).name} on {DEVICE}: reference {len(ref)} "
          f"words / {len(ref_chars)} chars (+{len(overlap_words)} overlapping), "
          f"{dur:.0f}s; header artefacts: {len(HEADER.findall(text))}")
    print(f"{'Build':34s} {'WER':>7s} {'CER':>7s} {'Sub':>5s} {'Del':>5s} "
          f"{'Ins':>5s} {'Speed':>7s} {'Kommas':>7s}  Overlap")
    print(f"{'cohere-2 (' + label + ')':34s} {err/len(ref)*100:6.2f}% "
          f"{cer*100:6.2f}% {sub:5d} {dele:5d} {ins:5d} {dur/el:6.2f}x "
          f"{commas:6.2f}  {got}/{len(overlap_words)}")
    out = pathlib.Path(f"/tmp/cohere2_{pathlib.Path(wav_path).stem}_{arm.replace('@', '_')}.txt")
    out.write_text(text, encoding="utf-8")
    print(f"# transcript -> {out}")


def check_times(wav_path, arm):
    """Do the alignment heads time every word, in order, inside the audio?"""
    mode, size, lang, label = parse_arm(arm)
    audio, sr = sf.read(wav_path, dtype="float32")
    dur = len(audio) / sr
    proc, model = load(size)
    text, times = transcribe(proc, model, audio, mode, lang, timestamps=True)
    words = times["chunks"]
    starts = [w["timestamp"][0] for w in words]
    ends = [w["timestamp"][1] for w in words]
    backwards = sum(1 for a, b in zip(starts, starts[1:]) if b < a)
    lengths = np.array(ends) - np.array(starts)
    print(f"# {pathlib.Path(wav_path).name}, {label}: {len(text.split())} words in the text, "
          f"{len(words)} timed, {len(times['unaligned_words'])} unaligned, "
          f"alignment_error={times['alignment_error']!r}")
    print(f"  first {starts[0]:.2f}s, last end {ends[-1]:.2f}s of {dur:.1f}s; "
          f"starts going backwards: {backwards}; "
          f"word length median {np.median(lengths):.2f}s, max {lengths.max():.2f}s, "
          f"zero-length {int((lengths <= 0).sum())}")
    out = pathlib.Path(f"/tmp/cohere2_times_{pathlib.Path(wav_path).stem}_{arm.replace('@', '_')}.json")
    out.write_text(json.dumps(times, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"# times -> {out}")


def check_silence(arm):
    mode, size, lang, label = parse_arm(arm)
    proc, model = load(size)
    rng = np.random.default_rng(0)
    sr = 16000
    for name, level in (("digital silence", 0.0), ("noise -60 dBFS", 1e-3),
                        ("noise -40 dBFS", 1e-2)):
        audio = (rng.standard_normal(30 * sr) * level).astype(np.float32)
        text, _ = transcribe(proc, model, audio, mode, lang)
        print(f"{label:22s} {name:16s} -> {text!r}")


def score_fleurs(n, arm):
    import io
    from datasets import load_dataset, Audio
    mode, size, lang, label = parse_arm(arm)
    ds = load_dataset("google/fleurs", "de_de", split=f"test[:{n}]")
    # decode=False for the same reason as fleurs.py: datasets 5.x routes
    # decoding through torchcodec, whose bundled ffmpeg bindings do not find
    # Homebrew's libav*. The files are plain wav, so soundfile reads them.
    ds = ds.cast_column("audio", Audio(decode=False))

    proc, model = load(size)
    refw = errs = refc = cerr = 0
    secs = el = 0.0
    warmed = False
    for row in ds:
        a = row["audio"]
        data = a["bytes"] if a.get("bytes") else open(a["path"], "rb").read()
        audio, sr = sf.read(io.BytesIO(data), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = np.ascontiguousarray(audio)
        if not warmed:
            warm_up(proc, model, audio, sr, mode, lang)
            warmed = True
        secs += len(audio) / sr
        t0 = time.time()
        text, _ = transcribe(proc, model, audio, mode, lang)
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
    print(f"{'cohere-2 (' + label + ')':34s} {errs/refw*100:6.2f}% "
          f"{cerr/refc*100:6.2f}% {secs/el:6.2f}x")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    mode = sys.argv[1]
    if mode == "ref":
        score_reference(sys.argv[2], sys.argv[3],
                        sys.argv[4] if len(sys.argv) > 4 else "clean")
    elif mode == "fleurs":
        score_fleurs(int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "clean")
    elif mode == "times":
        check_times(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "clean")
    elif mode == "silence":
        check_silence(sys.argv[2] if len(sys.argv) > 2 else "clean")
    else:
        sys.exit(__doc__)
