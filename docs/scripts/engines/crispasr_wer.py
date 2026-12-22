"""CrispASR's Cohere Transcribe 2.0 and Voxtral against the same yardsticks.

[CrispASR](https://github.com/CrispStrobe/CrispASR) is a C++/GGML runtime (MIT)
carrying Whisper, Cohere Transcribe 2.0, Voxtral and many more behind one CLI
and C-ABI, on CPU, CUDA, Metal and Vulkan. Upstream considers it as noScribe's
single backend (kaixxx/noScribe issue 393), so the questions are: do its
quantised Cohere GGUFs transcribe our German references as the transformers
reference does (`cohere2_asr_wer.py`), what does quantisation cost, and how
does its Voxtral compare with this fork's MLX engine -- on short passages and
on 35-minute meetings, where a single autoregressive decode without a loop
guard is the risk.

Scored with the *identical* normalisation and edit distance as
docs/scripts/wer.py. Driven through the CLI; audio must be 16 kHz mono WAV.

    python docs/scripts/engines/crispasr_wer.py ref    <cli> <gguf> <reference.txt> <audio.wav> [opts]
    python docs/scripts/engines/crispasr_wer.py fleurs <cli> <gguf> <n_samples> [opts]
    python docs/scripts/engines/crispasr_wer.py ami    <cli> <gguf> <meeting> [opts]
    python docs/scripts/engines/crispasr_wer.py amiscore <meeting> <words.json> <label>

opts: --lang de (default de; ami uses en), --mode clean|verbatim (Cohere's
transcript mode, default clean; ami uses verbatim), --cpu (no GPU),
--threads N, --align (Voxtral: word times from CrispASR's CTC aligner, `-am auto`),
--chunk N (cut the audio into N-second pieces decoded separately; Voxtral
otherwise decodes a whole file in one context), --timeout N (give up after N
seconds), --nowarm (skip the warm-up run, for engines too slow to run twice).

`ami` scores one AMI Mix-Headset meeting (wav and manual word annotation under
$AMI_DIR, default benchmarks-local/ami): word error against the annotated
words in time order, how many of the annotated fillers come out, and -- where
the engine times its words -- how far its word starts sit from the annotated
ones. `amiscore` applies the same scoring to any words.json
([{"word", "start", "end"}, ...]) from another engine.
"""
import json, os, pathlib, re, signal, subprocess, sys, tempfile, time
import xml.etree.ElementTree as ET

import numpy as np
import soundfile as sf

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

# Reuse norm/wer/OVERLAP from wer.py verbatim -- the metric must not drift.
_src = open(REPO / "docs/scripts/wer.py", encoding="utf-8").read()
_src = _src.split("def main()")[0].replace(
    "from noScribe.voxtral_engine import _Voxtral", "")
_ns = {"__file__": str(REPO / "docs/scripts/wer.py")}
exec(_src, _ns)
norm, wer, OVERLAP = _ns["norm"], _ns["wer"], _ns["OVERLAP"]

AMI_DIR = pathlib.Path(os.environ.get("AMI_DIR", REPO / "benchmarks-local/ami"))
# AMI writes hesitations as words; these are the ones a verbatim engine should keep.
FILLERS = {"um", "uh", "hmm", "mm", "mmm", "uh huh", "mm hmm", "um hmm", "er", "erm", "ah", "oh"}


def opts(argv):
    o = {"lang": None, "mode": None, "cpu": False, "threads": 8, "align": False,
         "chunk": None, "timeout": None, "warm": True}
    it = iter(argv)
    for a in it:
        if a == "--lang": o["lang"] = next(it)
        elif a == "--mode": o["mode"] = next(it)
        elif a == "--cpu": o["cpu"] = True
        elif a == "--threads": o["threads"] = int(next(it))
        elif a == "--align": o["align"] = True
        elif a == "--chunk": o["chunk"] = int(next(it))
        elif a == "--timeout": o["timeout"] = int(next(it))
        elif a == "--nowarm": o["warm"] = False
        else: sys.exit(f"unknown option {a}\n{__doc__}")
    return o


def label(gguf, o):
    bits = [pathlib.Path(gguf).stem]
    if o["mode"]: bits.append(o["mode"])
    if o["align"]: bits.append("aligned")
    if o["chunk"]: bits.append(f"{o['chunk']} s pieces")
    bits.append("cpu" if o["cpu"] else "metal")
    return ", ".join(bits)


def run(cli, gguf, wav, o):
    """Transcribe one file; returns (text, words, seconds, peak RSS in GB).

    Read from `-ojf`, not stdout: the CLI prints banners around the text.
    Words carry their times in `offsets` (milliseconds).
    """
    with tempfile.TemporaryDirectory() as tmp:
        base = pathlib.Path(tmp) / "out"
        cmd = ["/usr/bin/time", "-l", cli, "-m", str(gguf), "-f", str(wav),
               "-l", o["lang"], "-t", str(o["threads"]), "-ojf", "-of", str(base)]
        if o["mode"]: cmd += ["--transcript-mode", o["mode"]]
        if o["cpu"]: cmd += ["--no-gpu"]
        if o["align"]: cmd += ["-am", "auto"]
        if o["chunk"]: cmd += ["--chunk-seconds", str(o["chunk"])]
        t0 = time.time()
        # Its own process group, so a timeout ends crispasr itself and not
        # only the `time` wrapper in front of it -- killing the wrapper alone
        # left crispasr running on the GPU for hours.
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, start_new_session=True)
        try:
            _, err = p.communicate(timeout=o["timeout"])
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.communicate()
            sys.exit(f"crispasr ({label(gguf, o)}) on {pathlib.Path(wav).name}: "
                     f"TIMEOUT after {o['timeout']} s")
        el = time.time() - t0
        if p.returncode != 0:
            sys.exit(f"crispasr failed ({p.returncode}):\n{err[-3000:]}")
        rss = re.search(r"(\d+)\s+maximum resident set size", err)
        doc = json.loads((base.with_suffix(".json")).read_text(encoding="utf-8"))
    segs = doc.get("transcription", [])
    text = " ".join(s.get("text", "").strip() for s in segs)
    words = [{"word": w.get("text", ""),
              "start": w["offsets"]["from"] / 1000, "end": w["offsets"]["to"] / 1000}
             for s in segs for w in s.get("words", []) if "offsets" in w]
    return text, words, el, (int(rss.group(1)) / 1e9 if rss else float("nan"))


def score_reference(cli, gguf, ref_path, wav_path, o):
    o["lang"] = o["lang"] or "de"
    o["mode"] = o["mode"] or ("clean" if "cohere" in str(gguf) else None)
    raw = open(ref_path, encoding="utf-8").read()
    overlap_words = norm(" ".join(OVERLAP.findall(raw)))
    ref = norm(OVERLAP.sub(" ", raw))
    ref_chars = "".join(ref)
    dur = sf.info(wav_path).duration
    if o["warm"]:
        run(cli, gguf, wav_path, o)                 # warm-up: Metal compiles kernels
    text, _, el, rss = run(cli, gguf, wav_path, o)
    hyp = norm(text)
    err, sub, dele, ins = wer(ref, hyp)
    cer = wer(ref_chars, "".join(hyp))[0] / max(1, len(ref_chars))
    got = sum(1 for w in overlap_words if w in hyp) if overlap_words else 0
    commas = text.count(",") / max(1, len(text.split())) * 100
    print(f"# {pathlib.Path(wav_path).name}: {len(ref)} words, {dur:.0f}s; "
          f"speed includes model load")
    print(f"{'crispasr (' + label(gguf, o) + ')':58s} {err/len(ref)*100:6.2f}% "
          f"{cer*100:6.2f}% {sub:4d} {dele:4d} {ins:4d} {dur/el:6.2f}x "
          f"{commas:6.2f} {got}/{len(overlap_words)} {rss:5.2f}GB")
    out = pathlib.Path(f"/tmp/crispasr_{pathlib.Path(wav_path).stem}_{pathlib.Path(gguf).stem}"
                       f"{'_' + o['mode'] if o['mode'] else ''}{'_cpu' if o['cpu'] else ''}.txt")
    out.write_text(text, encoding="utf-8")
    print(f"# transcript -> {out}")


def score_fleurs(cli, gguf, n, o):
    import io
    from datasets import load_dataset, Audio
    o["lang"] = o["lang"] or "de"
    o["mode"] = o["mode"] or ("clean" if "cohere" in str(gguf) else None)
    ds = load_dataset("google/fleurs", "de_de", split=f"test[:{n}]")
    ds = ds.cast_column("audio", Audio(decode=False))   # see fleurs.py
    refw = errs = refc = cerr = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, row in enumerate(ds):
            a = row["audio"]
            data = a["bytes"] if a.get("bytes") else open(a["path"], "rb").read()
            audio, sr = sf.read(io.BytesIO(data), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            wav = pathlib.Path(tmp) / f"{i}.wav"
            sf.write(wav, audio, sr, subtype="PCM_16")
            text, _, _, _ = run(cli, gguf, wav, o)
            ref, hyp = norm(row["transcription"]), norm(text)
            errs += wer(ref, hyp)[0]
            refw += len(ref)
            rc = "".join(ref)
            cerr += wer(rc, "".join(hyp))[0]
            refc += len(rc)
    print(f"# FLEURS de_de test[:{n}] -- {refw} reference words")
    print(f"{'crispasr (' + label(gguf, o) + ')':58s} {errs/refw*100:6.2f}% {cerr/refc*100:6.2f}%")


# ---- AMI -------------------------------------------------------------------

def ami_reference(meeting):
    """Annotated words of all speakers, in time order: (start, end, word)."""
    ref = []
    for f in sorted((AMI_DIR / "annot" / "words").glob(f"{meeting}.*.words.xml")):
        for w in ET.parse(f).getroot():
            if w.tag != "w" or w.get("punc") or w.get("starttime") is None:
                continue
            for tok in norm(w.text or ""):
                ref.append((float(w.get("starttime")), float(w.get("endtime")), tok))
    ref.sort()
    return ref


def _align(ref, hyp):
    """Matched word pairs (i, j), for the filler and timing counts.

    difflib's matching blocks, not the edit-distance path: at meeting size
    (6000 x 6000 words) the pure-Python DP behind `wer` already takes a
    minute, and which of two equal-cost paths pairs a word does not move a
    median by a measurable amount.
    """
    import difflib
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    return [(blk.a + k, blk.b + k) for blk in sm.get_matching_blocks() for k in range(blk.size)]


def ami_score(meeting, words, name, seconds=None):
    ref = ami_reference(meeting)
    ref_tok = [r[2] for r in ref]
    hyp, hyp_t = [], []
    for w in words:
        for tok in norm(w["word"]):
            hyp.append(tok)
            hyp_t.append(w.get("start"))
    err = wer(ref_tok, hyp)
    # The same, with fillers struck from both sides: an engine that leaves
    # them out by design (Voxtral, Whisper's default) is then not charged
    # for it, and one that writes them is not charged for writing them wrong.
    ref_nf = [t for t in ref_tok if t not in FILLERS]
    err_nf = wer(ref_nf, [t for t in hyp if t not in FILLERS])
    pairs = _align(ref_tok, hyp)
    fill_ref = [k for k, t in enumerate(ref_tok) if t in FILLERS]
    matched = {i for i, _ in pairs}
    fill_hit = sum(1 for k in fill_ref if k in matched)
    fill_hyp = sum(1 for t in hyp if t in FILLERS)
    dt = [abs(hyp_t[j] - ref[i][0]) for i, j in pairs if hyp_t[j] is not None]
    dur = sf.info(AMI_DIR / f"{meeting}.wav").duration
    timing = (f"start err median {np.median(dt)*1000:4.0f} ms, "
              f"<=100 ms {np.mean(np.array(dt) <= 0.1)*100:4.1f} %, "
              f"<=500 ms {np.mean(np.array(dt) <= 0.5)*100:4.1f} %") if dt else "no word times"
    speed = f"{dur/seconds:5.1f}x" if seconds else "  -  "
    print(f"{meeting} {name:44s} WER {err[0]/len(ref_tok)*100:5.2f}% "
          f"(S{err[1]} D{err[2]} I{err[3]}), no fillers {err_nf[0]/len(ref_nf)*100:5.2f}%  fillers {fill_hit}/{len(fill_ref)} "
          f"(written {fill_hyp})  {timing}  {speed}  [{len(ref_tok)} ref words, {dur/60:.1f} min]")


def score_ami(cli, gguf, meeting, o):
    o["lang"] = o["lang"] or "en"
    o["mode"] = o["mode"] or ("verbatim" if "cohere" in str(gguf) else None)
    text, words, el, rss = run(cli, gguf, AMI_DIR / f"{meeting}.wav", o)
    if not words:   # engines without word times: score the text alone
        words = [{"word": t, "start": None} for t in text.split()]
    name = "crispasr " + label(gguf, o) + f", {rss:.1f} GB"
    out = pathlib.Path(f"/tmp/crispasr_ami_{meeting}_{pathlib.Path(gguf).stem}.json")
    out.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    ami_score(meeting, words, name, el)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    mode = sys.argv[1]
    if mode == "ref":
        score_reference(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], opts(sys.argv[6:]))
    elif mode == "fleurs":
        score_fleurs(sys.argv[2], sys.argv[3], int(sys.argv[4]), opts(sys.argv[5:]))
    elif mode == "ami":
        score_ami(sys.argv[2], sys.argv[3], sys.argv[4], opts(sys.argv[5:]))
    elif mode == "amiscore":
        ami_score(sys.argv[2], json.loads(pathlib.Path(sys.argv[3]).read_text()), sys.argv[4])
    else:
        sys.exit(__doc__)
