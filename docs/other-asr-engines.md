# Other ASR engines, measured against Voxtral

Is anything else better for German interview audio yet? Nine engines have been
measured against the shipped `voxtral-mini-8bit` build, and none has replaced
it. This file is the record, so the same candidate is not re-evaluated from
scratch every time it trends. Which *Voxtral* build to ship is a different
question and lives in [voxtral-quantisation.md](voxtral-quantisation.md).

## How these numbers are made

One harness, one metric, for every engine: the scripts under
`docs/scripts/engines/` reuse `norm` and `wer` from `docs/scripts/wer.py`
unchanged, so a row here is comparable with a row there.
`docs/scripts/engines/README.md` has the shape they share and how to add one.

Three yardsticks, deliberately unequal:

* **Hard passage** — 422 words, two minutes, hand-corrected: overlapping speech,
  crosstalk, brand names, a dialect speaker. The hardest thing here.
* **Second reference** — 859 words, five minutes, a video call, hand-corrected:
  real conversation, cleaner recording.
* **FLEURS German** — 100 read-aloud recordings, 25 minutes, public benchmark.

The reason for all three is the finding that keeps repeating below: **a model
can top the read-aloud benchmark and be unusable for interview work.** Speeds
measured on MPS are indicative only — the same clip has measured 2.04x cold and
4.45x warm in one session.

> **A note on the second reference.** It was produced by hand-correcting this
> engine's own draft, so scores on it flatter Voxtral by construction. Under
> the max floor 1.98 % / 1.09 % was the honest figure, re-scored 2026-08-22
> under mlx-voxtral 0.0.6; today's engine scores 2.68 % / 1.68 % (see † below
> the tables). An earlier **0.81 % / 0.64 %** circulated and should not
> be quoted: it was the residual distance to the very draft the reference was
> corrected from — two substitutions on 859 words of conversational audio was
> implausibly good, and that was the tell. Comparisons keep their direction
> either way, with a smaller multiplier.

## The three tables

**Hard passage, 422 words.** Ranked by word error.

| Engine | WER | CER | Sub | Del | Ins | Speed | Commas/100w |
|---|---:|---:|---:|---:|---:|---:|---:|
| transcribe.cpp Q8_0, `--language de` | **4.98 %** | 3.83 % | 10 | 10 | 1 | 7.11x | — |
| CrispASR Voxtral Q8_0, patched ¶ | **4.98 %** | 3.83 % | 10 | 10 | 1 | 2.36x ‡ | — |
| **voxtral-mini-8bit** † | 5.45 % | 3.29 % | 13 | 8 | 2 | 7.0–7.2x | 10.87 |
| transcribe.cpp Q8_0, auto | 5.45 % | 3.83 % | 11 | 10 | 2 | 7.10x | — |
| cohere-transcribe-2.0, clean | 6.87 % | **1.97 %** | 20 | 2 | 7 | 13.0x | 12.38 |
| CrispASR cohere-2.0 Q5_K, clean | 6.87 % | **1.97 %** | 20 | 2 | 7 | 23.2x ‡ | 12.38 |
| CrispASR cohere-2.0-nano Q8_0, clean | 7.35 % | 3.15 % | 21 | 2 | 8 | **53.6x** ‡ | 12.09 |
| cohere-transcribe-2.0-nano, clean | 7.82 % | 3.34 % | 22 | 2 | 9 | 31.8x | 12.06 |
| whisper-fast | 8.06 % | 3.34 % | 22 | 4 | 8 | 2.43x | 10.62 |
| whisper large-v3-turbo, int8 CPU (2026-12-10) | 8.29 % | 3.20 % | 23 | 4 | 8 | 2.31x ‡ | — |
| crisperwhisper-2.0-large, verbatim | 9.95 % | 4.13 % | 27 | 3 | 12 | ≈0.5–0.7× Voxtral | 13.15 |
| cohere-transcribe (03-2026) | 10.43 % | 3.69 % | 25 | 4 | 15 | 16.58x | 11.74 |
| crisperwhisper-2.0-large, intended | 10.66 % | 6.00 % | 22 | 18 | 5 | ≈0.55× Voxtral | 12.06 |
| qwen3-asr-1.7b, 60 s chunks | 10.90 % | 4.33 % | 29 | 5 | 12 | — | 8.73 |
| qwen3-asr-1.7b, one pass | 11.14 % | 4.08 % | 31 | 4 | 12 | — | 0 |
| qwen3-asr-1.7b, auto language | 11.85 % | 4.33 % | 32 | 5 | 13 | — | — |
| vibevoice-asr | 13.03 % | 6.98 % | 34 | 2 | 19 | 0.66x | **11.34** |
| nemotron-3.5-asr, `de-DE` | 14.45 % | 6.54 % | 47 | 3 | 11 | 5.15x | 8.60 |
| parakeet-tdt-0.6b-v3, beam 5 | 14.69 % | 6.49 % | 49 | 6 | 7 | 9.13x | — |
| parakeet-tdt-0.6b-v3, greedy | 18.01 % | 9.88 % | 49 | 20 | 7 | 26.47x | — |

**Second reference, 859 words.**

| Engine | WER | CER | Sub | Del | Ins | Speed |
|---|---:|---:|---:|---:|---:|---:|
| CrispASR Voxtral Q8_0, patched ¶ § | **1.28 %** | **0.81 %** | 7 | 3 | 1 | 2.56x ‡ |
| transcribe.cpp Q8_0, `--language de` | 2.10 % | 1.33 % | 12 | 5 | 1 | 8.25x |
| **voxtral-mini-8bit** † | 2.68 % | 1.68 % | 11 | 9 | 3 | 7.97x |
| whisper large-v3-turbo, int8 CPU (2026-12-10) | 5.82 % | 3.50 % | 22 | 14 | 14 | 2.28x ‡ |
| CrispASR cohere-2.0 Q5_K, clean | 6.52 % | 4.00 % | 21 | 17 | 18 | 26.8x ‡ |
| cohere-transcribe-2.0, clean | 7.10 % | 4.20 % | 23 | 17 | 21 | 20.6x |
| parakeet-tdt-0.6b-v3, beam 5 | 8.50 % | 5.18 % | 34 | 15 | 24 | 10.30x |
| cohere-transcribe-2.0-nano, clean | 8.73 % | 4.94 % | 29 | 16 | 30 | 49.7x |
| CrispASR cohere-2.0-nano Q8_0, clean | 8.73 % | 4.94 % | 29 | 16 | 30 | **52.1x** ‡ |
| cohere-transcribe (03-2026) | 9.20 % | 6.12 % | — | — | — | 27.93x |
| crisperwhisper-2.0-large, intended | 10.36 % | 6.89 % | 31 | 45 | 13 | ≈0.55× Voxtral |
| parakeet-tdt-0.6b-v3, greedy | 10.59 % | 6.81 % | 36 | 14 | 41 | 41.75x |
| crisperwhisper-2.0-large, verbatim | 10.83 % | 6.42 % | 38 | 10 | 45 | ≈0.65× Voxtral |
| qwen3-asr-1.7b, 60 s chunks | 10.83 % | 6.69 % | 36 | 16 | 41 | — |
| qwen3-asr-1.7b, one pass | 12.11 % | 7.01 % | 43 | 17 | 44 | — |
| vibevoice-asr | 12.34 % | 7.58 % | 35 | 10 | 61 | 0.87x |
| nemotron-3.5-asr, `de-DE` | 17.69 % | 9.28 % | 63 | 20 | 69 | 7.69x |

**FLEURS German, 100 recordings.** The ranking inverts almost completely.

| Engine | WER | CER | Speed |
|---|---:|---:|---:|
| CrispASR cohere-2.0 Q5_K, clean | **2.87 %** | 1.04 % | — |
| **cohere-transcribe-2.0, clean** | 2.95 % | **0.97 %** | — |
| CrispASR cohere-2.0 Q8_0, clean | 2.99 % | 1.08 % | — |
| CrispASR cohere-2.0-nano Q8_0, clean | 3.84 % | 1.47 % | — |
| cohere-transcribe-2.0-nano, clean | 3.88 % | 1.48 % | 29.2x |
| qwen3-asr-1.7b | 3.96 % | 1.23 % | — |
| whisper-precise | 4.05 % | 1.40 % | 4.11x |
| cohere-transcribe (03-2026) | 4.55 % | 1.85 % | 13.51x |
| voxtral-mini-8bit † | 4.89 % | 1.50 % | 7.64x |
| parakeet-tdt-0.6b-v3, greedy | 4.81 % | 2.15 % | **44.45x** |
| crisperwhisper-2.0-large, intended | 5.40 % | 3.75 % | — |
| crisperwhisper-2.0-large, verbatim | 5.40 % | 4.87 % | — |
| vibevoice-asr | 8.26 % | 5.84 % | — |
| nemotron-3.5-asr, `de-DE` | 11.00 % | 5.80 % | 7.95x |

† The shipped engine as it is today: log-Mel floor from a percentile
(`voxtral-mel-clamp-floor.md`), re-run 2026-12-10 and reproduced to the
second decimal. Until 2026-08-23 the floor came from the maximum, and the
engine scored 4.27 % / 3.39 %, 1.98 % / 1.09 % and 4.81 % / 1.44 % on these
three yardsticks; the older comparisons further down (transcribe.cpp, the
first Cohere) were made against those figures. The percentile moves single
passages by a few words either way and helps on recordings with a loud
transient; why it was adopted is in that write-up.

‡ Measured 2026-12-10 on an M4 with 16 GB, warm, load included; everything
unmarked on an M1 Max. MLX Voxtral runs about three times slower on the M4
(2.4x against 7–8x), so compare ‡ speeds with each other only.

§ Flattered twice over: the reference is a corrected Voxtral draft, and
that draft was made by mlx-voxtral 0.0.5, which took the log-Mel floor from
the maximum of each 30-s block -- exactly what CrispASR does
(`GlobalClipMax` per 30-s window). CrispASR reproduces the conditions the
draft was written under. Not evidence that it hears better; see the CrispASR
section.

¶ With a 14-line patch to CrispASR v0.8.58 that leaves the output
byte-identical, merged upstream after that release (see the CrispASR
section). Released v0.8.58 runs the same
files at 0.38x and 0.17x.

Read the three together and the pattern is the whole point: on FLEURS the field
is separated by tenths of a point and Voxtral is mid-table; on real conversation
the same field spreads over an order of magnitude and the order reverses.

---

## transcribe.cpp's Voxtral — on par, and that is the finding

[transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) is a GGML
speech-to-text library (MIT) carrying Voxtral alongside fifteen other families,
with Metal, CUDA, Vulkan and HIP backends. It is the only route we know to
*this* model on hardware MLX cannot reach — which is the whole reason to measure
it, since the engine is otherwise Apple-Silicon-only. Built from source (Metal),
`Voxtral-Mini-3B-2507-Q8_0.gguf` from the project's own GGUF repo, with our own
build re-run the same day so both columns come from one machine and one pin.

**Identical substitution counts on both passages** (10 and 12), the difference
sitting in one or two extra deletions — inside the ±1.8 to ±2.5 CER points a
passage this size can resolve. The two engines are indistinguishable on this
material, at the same speed.

**The expected failure did not appear.** [Issue #82](https://github.com/handy-computer/transcribe.cpp/issues/82)
reports Voxtral's Tekken tokenizer as unimplemented there, with the loader
falling back to qwen2 pretokenization and producing German word-level garbles
("Publikum" → "Pubikom"). That is the defect this measurement was designed to
catch, and on 1281 words of German it did not show: a near-miss scan over every
produced word absent from the reference turns up three pairs, all ordinary
mishearings (`geworden` for `geboren`, `schokopourridge` for `schokoporridge`)
rather than dropped-letter garbles. The issue may be real on other material or
other quants; it is not visible here, at Q8_0, on this audio.

So the quality objection to a cross-platform Voxtral does not survive contact
with the measurement. What remains is engine-level, not model-level, and is
recorded nowhere else, so here it is: transcribe.cpp advertises
`TRANSCRIBE_TIMESTAMPS_NONE` for Voxtral; there is no repetition/loop defence on
its causal-LM path (the only compression-ratio gate in that tree is Whisper's
2.4, which we measured as too coarse); and a C API cannot hand us the logits
processor the loop breaker rides on.

## Parakeet-TDT — rejected

`nvidia/parakeet-tdt-0.6b-v3`: a FastConformer encoder with a Token-and-Duration
Transducer decoder, 0.6B parameters, CC-BY-4.0, 25 European languages including
German, and — unlike anything else here — distributed as MLX, ONNX, CoreML and
GGUF, so it would run on Windows and Linux CPUs too. A transducer also cannot do
several things this engine defends against: it emits tokens bound to audio
frames, so repetition loops, whole-chunk language drift and a dropped head are
structurally impossible, and word timestamps fall out of the predicted durations
instead of needing a CTC aligner. Measured via `parakeet-mlx` 0.5.2 at bf16.

**On FLEURS it ties Voxtral to the second decimal, and on conversation it is
four to five times behind.** That is the benchmark's whole worth here.

**The failure has a name: uncontrolled code-switching.** v3 is multilingual with
no language conditioning — no language token, so `transcribe()` has no
`language` argument. When the acoustics get ambiguous it writes German function
words as their English homophones: *und* as "and", *wenn* as "when", *es ist* as
"it is", *gut* as "good", *ja* as "yeah". Counted: **14 English function-word
tokens in 407 words** on the hard passage, **0 in 882 words** on the cleaner
second reference. It is triggered by audio quality, and no input suppresses it.

The error *profile* is the second problem: 49 substitutions against Voxtral's 10
on the same passage. Parakeet replaces where Voxtral omits, and a wrong word
survives proof-reading in a way a missing one does not — the same argument that
decided against `whisper-precise`. Beam search (width 5) is worth having if the
model is ever revisited: it cuts deletions from 20 to 6 and roughly 3 WER
points, for two thirds of the throughput.

## Nemotron 3.5 ASR — the language prompt works, the recognition does not

`nvidia/nemotron-3.5-asr-streaming-0.6b` (2026-09): a cache-aware streaming
FastConformer-RNNT, 0.6B parameters, OpenMDW-1.1, 40 language-locales — the
multilingual successor in Parakeet's line, with the one thing Parakeet lacked: a
language prompt, a one-hot vector joined to every encoder frame. Measured via
mlx-audio (`stt/models/nemotron_asr`, `mlx-community/nemotron-3.5-asr-streaming-0.6b`,
bf16) at its largest chunk, 1120 ms; 560 ms and automatic language detection land
within a point either way.

**The prompt cures the code-switching.** Zero English function words on either
reference (Parakeet: 14 in 407 on the hard passage), and it demonstrably reaches
the model — prompted `en-US`, the hard passage collapses to 51 % WER with 163
deletions.

**What is left is Parakeet's error profile without the English.** 47
substitutions against 3 deletions on the hard passage: wrong inflections
(`isst` → `ist`, `die` → `der`), split or misheard compounds and brand names,
invented replacement words. It writes no digits and assembles numbers wrongly
(1940 as "eintausend hundertvierzig"), keeps fillers and stutters (15 `äh`/`ähm`
on the second reference; without them it would score 16.2 % instead of 17.7 %),
and sets a third fewer commas than Whisper or Voxtral. On conversation it ends
level with Parakeet on the hard passage and last on the second reference, and it
is also last on FLEURS — the model card's 8.31 % there uses a normalisation that
maps number words to digits, ours does not. Discussion #11 on the model page
reports the same for German; NVIDIA points to word boosting, LM fusion or
fine-tuning. Worth a second look only if a German fine-tune appears.

## Qwen3-ASR-1.7B — wins the benchmark, loses the job

`Qwen/Qwen3-ASR-1.7B-hf` is the Voxtral principle at half the size: an audio
encoder in front of a Qwen3-Omni language model, Apache-2.0, 30 languages. Two
things make it easier to try than anything else here — **transformers supports it
natively** (`AutoModelForMultimodalLM`, no new dependency in this venv) — and it
takes an explicit language as well as a free-form context prompt.

On FLEURS German it is the best model this project has measured, ahead of
Whisper and of the shipped Voxtral build in both words and characters. On the
two conversational references it is two to six times behind. The cause is not
code-switching — there is none, and forcing the language buys only 0.7 WER
points over auto-detect. It simply hears this material less well.

Three findings that outlive the verdict:

**Punctuation collapses on long input, and chunking fixes it.** Fed the whole
120 s or 300 s clip, the model returns text with *zero* commas and *zero* full
stops. Cut into ~60 s windows it punctuates normally — 8.73 and 10.33 commas per
100 words, against Whisper's 10.62 and Voxtral's 10.87. A length sweep puts the
usable band at roughly 30–90 s. The card advertises long audio; for German prose
output it does not hold, and any engine built on this model would have to chunk
far more aggressively than Voxtral does.

**The context prompt is a real hotword mechanism — the thing Voxtral lacks.**
With `Vocabulary: …` in the system message, "Vita Flor" becomes "VitaFlor",
"Son Vita" becomes "Sonvita" and a mangled compound comes back correct, on a
controlled 30 s clip with no other change to the text. Over the full passage it
costs nothing in word error (10.90 % either way) and 0.05 points of character
error. This is exactly what `voxtral_corrections.yml` exists to work around, and
it is the one capability that would argue for the model.

**But it is paid for in punctuation:** the same vocabulary hint halves comma
density, 8.73 to 4.28 per 100 words. A term list behaves as a decode
perturbation here too, just a cheaper one than in Voxtral — the same phenomenon
as the `repetition_penalty` default, and a reminder to measure punctuation
whenever a decode-level knob is turned.

Two implementation notes for anyone who picks this up. The `prompt=` argument
documented on `apply_transcription_request` **does not exist** in transformers
5.15.0.dev0 — it lands in `**kwargs` and is dropped with a warning; the context
has to go into a system message next to the language, which is what the chat
template concatenates anyway. And an MLX port would be the honest place to
measure throughput.

## VibeVoice-ASR — the architecture works, the recognition does not

`microsoft/VibeVoice-ASR-HF` is not another engine behind the same seam. It does
ASR, diarization and timestamping in **one pass** and emits speaker-attributed
segments directly — noScribe's whole pipeline collapsed into one model. MIT,
16.7 GB in bf16, transformers-native, with 4-bit and 8-bit MLX ports from
mlx-community.

FLEURS is arguably the wrong test for it — its design point is an hour of
multi-speaker audio, not a 15-second clip, and one of the 100 clips came back as
nothing but a `[Silence]` tag. Take the 8.26 % as a lower bound rather than a
verdict.

**The diarization, however, is the real thing.** Frame by frame against
noScribe's own pyannote pipeline on the same two clips, 10 ms resolution, best
speaker permutation:

| | speakers | segments | timeline labelled | agreement with pyannote |
|---|---:|---:|---:|---:|
| hard passage | 2 vs 2 | 16 vs 22 | 100 % vs 96.4 % | **98.2 %** |
| second reference | 2 vs 2 | 19 vs 52 | 97.1 % vs 93.3 % | **97.5 %** |

Same speaker count, and near-total agreement on who is speaking — from a model
that produced the transcript in the same forward pass. The segmentation is much
coarser (16 and 19 turns against 22 and 52), a problem for subtitle cues but not
for speaker attribution. It also punctuates better than anything else measured
here (11.34 and 12.57 commas per 100 words) and labels non-speech explicitly
(`[Silence]`, `[Human Sounds]`); those tags are stripped before scoring, and
leaving them in costs 3.3 WER points on FLEURS.

**Not adopted, and the reason is only recognition.** Three times Voxtral's word
error on the hard passage, six times on the second reference, and 0.66–0.87x
realtime on MPS — slower than the two-stage pipeline it would replace, in which
pyannote is cheap and Voxtral runs at 6.6x. But the architecture is validated,
and that is worth writing down: **a single model really can deliver speaker,
time and text at pyannote-grade diarization quality.** The thing to watch is a
model of this shape that hears German conversation as well as Voxtral does.
Nothing here suggests that is far off.

## Cohere Transcribe — the best challenger so far, still not close enough

`CohereLabs/cohere-transcribe-03-2026`, from the leaderboard below: ~2B
parameters, Apache-2.0, 3.9 GB, transformers-native, best open-weight model on
the leaderboard's English long-form tab. Measured at bf16 on MPS, language
forced to `de`.

**On the hard passage its character error is within noise of Voxtral's** — 3.69
against 3.39, where this project's noise floor is ~0.15 points and a single
build's word-error interval is ±3. By the measure that tracks what was *heard*
rather than how it was spelled, a 2B model at 16x realtime is level with the 3B
Voxtral build at 6.8x, on the hardest audio here. That is the best result any
challenger has produced.

**The second reference decides it anyway:** 9.20 % against 1.98 %, character
error 6.12 against 1.09 — a factor of five, far outside anything the error bars
cover, on the larger of the two references.

Three limitations from its own model card, all of which matter for an engine:

* **No timestamps, no diarization.** The tokenizer knows `<|timestamp|>` and
  `<|diarize|>` and the decoder prompt accepts them — leftovers of the training
  format. Setting them changes nothing useful (the diarize arm just truncates,
  307 words against 426), and the card says the model does not feature either.
  Word timestamps would still need the CTC aligner.
* **No language detection**, and explicitly inconsistent on code-switched audio.
  noScribe's "Auto" would have to be resolved before the engine is called.
* **It hallucinates on silence** and wants a VAD or noise gate in front. Visible
  here: the first window opens with a header of its own, `Input transcript
  corrected:`, once per file, regardless of the context slot. Stripped before
  scoring; leaving it in costs 0.7 WER points.

Not adopted. But it is the first challenger where the gap is about a specific
weakness rather than the whole model, and its ecosystem is the broadest of
anything here — transformers, vLLM, mlx-audio, ONNX, GGUF, a Rust port and a
WebGPU demo. Worth re-measuring when Cohere ships a successor -- done, next
section.

## Cohere Transcribe 2.0 — level with Voxtral on the hard passage, not on the video call

`CohereLabs/cohere-transcribe-2.0` (2B) and `-2.0-nano` (450M), released
2026-12, Apache-2.0, not gated. Measured 2026-12-09 under transformers 5.27.0
(`cohere_asr_v2`), bf16 on MPS, language `de`, transcript mode `clean` unless
said otherwise; script `docs/scripts/engines/cohere2_asr_wer.py`. Measured
because a proposal upstream (kaixxx/noScribe issue 393) wants it as a local
engine, with French numbers against Whisper only.

**Against its predecessor it is better everywhere:** hard passage 10.43 →
6.87 % WER and 3.69 → 1.97 % CER; second reference 9.20 → 7.10 % and 6.12 →
4.20 %; FLEURS 4.55 → 2.95 %. Nano, a quarter of the size, still beats the
predecessor on every yardstick.

**On the hard passage the 2B model hears at least as well as Voxtral.** Its
character error is 1.97 % against Voxtral's 3.29 % -- far beyond the ~0.15
points of run-to-run noise, though inside the ±1.8 to ±2.5 CER points a
passage this size can resolve, so level, not better. The word error stays higher (6.87 against 5.45 %), and the
diff says why: of its 29 word errors about a dozen are spelling, not hearing --
a product name spelled the English way (three times), compounds split
into two words (three times, two errors each), `Oil` for `Öl`, a plural `-s`,
colloquial `hör` for `höre`. Counted as words that is a gap; counted as what
was heard, it is not.

**On the video call the gap stays large:** 7.10 % against 2.68 %, character
error 4.20 against 1.68. The reference flatters Voxtral by construction (it is
Voxtral's draft, corrected), and part of the gap is that: many of the 21
insertions are backchannels and short interjections (`mhm`, `so`, `das ist
also`, `sagt okay komm`) that Voxtral leaves out and the corrected draft
therefore never had. Whether they are spoken can only be decided by ear. The
rest are real mishearings -- `konvertiert` dropped, `lässt dann` → `lästern`,
`denke ich` → `ding`, `meine Nachbarin` lost, `Diuretikum` → `Diuron`. One
"error" is the reference's own: it spells `Beckenentlagengeburten`, the model
the correct `Beckenendlagengeburten`.

**The three limitations of the predecessor are gone:**

* **Silence.** 30 s of digital silence, noise at −60 and at −40 dBFS: empty
  output from both sizes, with and without a language. The header the
  predecessor invented (`Input transcript corrected:`) does not appear in any
  transcript either.
* **Language detection.** `language=None` gives the same transcript on the hard
  passage and costs 0.23 points on the video call (2B; Nano identical on both).
* **Word timestamps.** A CTC head on the encoder plus a word-boundary head
  time every word: 420 of 420 and 858 of 858, none unaligned, none out of
  order, none of zero length, all inside the audio (longest word 3.1 s). This
  checks that the times are sane, not that they are right -- there is no
  word-timed reference here. `align_word_timestamps` needs torchaudio's
  `forced_align`; the 2.11 in the venv has it.

**`verbatim` costs on these references, as it should:** they carry no fillers,
so verbatim adds insertions -- +0.24 and +2.33 points (2B), +0.24 and +1.75
(Nano). Comma density 12.4 (2B) and 12.1 (Nano), against Voxtral's 10.87.

**Speed is not settled.** 13--21x realtime for the 2B on the references and
30--50x for Nano, but the same 2B measured 6.4--7.7x on the `auto` runs straight
after and 1.1x on FLEURS's short clips -- the MPS variance this file warns
about, larger than usual. Not quoted for FLEURS.

Not adopted: the video call is still a factor of two and a half behind, and
on Apple Silicon Voxtral is there. But this is the first challenger whose
character error on the hard passage is below Voxtral's by more than run-to-run
noise, it brings what Voxtral lacks off Apple Silicon (CUDA and CPU, its own
timestamps), and it is ahead of Whisper where both were measured: on the hard
passage the 2B scores 6.87 % / 1.97 % against whisper-fast's 8.06 % / 3.34 %,
Nano is level with it (7.82 %), and on FLEURS both beat whisper-precise. As a
replacement for Whisper where Voxtral cannot run, it is the strongest candidate
measured here -- on German. (The video call had no Whisper row when this was
written; the CrispASR section below adds Whisper on four passages, where the
picture is less one-sided.)

*Practical note:* transformers 5.27 loads models with hub kernels on by default
and refuses to load at all without the `kernels` package, a new dependency of
that release. The script installs 5.27 with `--no-deps` in front of the venv and
passes `use_kernels=False`.

*Practical note:* the repo is gated (click-through) and its Xet transfer fails
with `Unable to parse string as hex hash value`. `HF_HUB_DISABLE_XET=1` in front
of the download falls back to plain HTTP and works.

## CrispASR — Cohere 2.0 as good as in transformers, Voxtral as fast as MLX once patched

[CrispASR](https://github.com/CrispStrobe/CrispASR) is a C++/GGML runtime
(MIT) that began as a fork of whisper.cpp and now carries 150 backends, 71 of
them speech synthesis. It runs on its own fork of ggml, with Metal, CUDA,
Vulkan and CPU backends. The project dates from March 2026. One maintainer
wrote about 6 100 of its commits, and the next contributor 47 (GitHub,
2026-12-10). Python wheels on PyPI bundle the native library; the CUDA and
Vulkan wheels come from the project's own index. Upstream
proposes it as the one backend for every platform, carrying Cohere 2.0, so it
was measured for both models that matter here: Cohere 2.0, and Voxtral, the
only route to it off Apple Silicon besides transcribe.cpp.

Setup: v0.8.58, built from source (Release, Metal). The GGUFs come from the
`cstr/` repos on the Hub, the conversions CrispASR's maintainer publishes.
Everything ran on an **M4 with 16 GB**, where this fork's MLX Voxtral then cut
long audio into 416-s passes (600-s ones since the memory model was refitted to
the bf16 features on 15 December 2026, as on a 32 GB M1 Max). Script:
`docs/scripts/engines/crispasr_wer.py`.

### Cohere 2.0 through CrispASR is Cohere 2.0

| Build | hard WER / CER | video call WER / CER | FLEURS WER | Speed (hard / call) | Peak |
|---|---:|---:|---:|---:|---:|
| 2B, transformers bf16 (MPS) | 6.87 / 1.97 | 7.10 / 4.20 | 2.95 | — | — |
| 2B Q8_0 | 6.87 / 1.97 | 6.87 / 4.07 | 2.99 | 23x / 28x | 2.8–3.0 GB |
| 2B Q5_K | 6.87 / 1.97 | 6.52 / 4.00 | 2.87 | 23x / 27x | 2.0–2.3 GB |
| 2B Q4_K | 7.11 / 2.06 | 6.40 / 4.00 | — | 25x / 28x | 1.7–2.0 GB |
| Nano, transformers bf16 (MPS) | 7.82 / 3.34 | 8.73 / 4.94 | 3.88 | — | — |
| Nano F16 | 7.58 / 3.20 | 8.73 / 4.94 | — | 59x / 78x | 1.3–1.5 GB |
| Nano Q8_0 | 7.35 / 3.15 | 8.73 / 4.94 | 3.84 | 54x / 52x | 0.9–1.1 GB |
| Nano Q5_K | 7.82 / 3.20 | 8.61 / 4.84 | — | 43x / 61x | 0.7–0.9 GB |
| Nano Q4_K | 8.06 / 3.29 | 8.61 / 5.03 | — | 38x / 64x | 0.65–0.9 GB |
| 2B Q5_K, **CPU only** (8 threads) | 6.87 / 1.97 | 6.87 / 4.20 | — | 5.0x / 4.0x | 2.3–3.2 GB |
| Nano Q8_0, **CPU only** | 7.35 / 3.15 | 8.73 / 4.94 | — | 10x / 28x | 1.1–1.2 GB |

Every quantisation down to 4 bit is within a few words of transformers. The
differences run both ways, and Nano's video call is identical to the word at
Q8_0 and F16. So the conversion is faithful, and **Q5_K is the build to use**:
no loss at 2 GB. On the CPU alone the 2B model still runs at four to five times
realtime and Nano at ten, both at the same accuracy (on an M4's performance
cores; a laptop x86 CPU will be slower). The speeds include model load.

`verbatim` mode costs what it cost in transformers, for the same reason: the
references carry no fillers. Hard passage 7.11 / 2.11 (2B), 7.82 / 3.49
(Nano); video call 9.66 / 6.27 and 10.48 / 6.39.

### Four German passages, with Whisper

The two references above plus two podcast passages of 360 s each (A and B in
`voxtral-quantisation.md`, re-run here; their references carry speaker labels,
which are stripped before scoring). All rows are from this machine and the
same day. Whisper is large-v3-turbo, the model behind both of noScribe's
Whisper settings, run as int8 on the CPU with beam 5 and no VAD filter (`fast`
and `precise` agree to the word on three passages; on podcast A `fast`
hallucinated, see below).

| Engine | hard (422 w) | video call (859 w) | podcast A (1103 w) | podcast B (1047 w) | mean WER / CER |
|---|---:|---:|---:|---:|---:|
| voxtral-mini-8bit (MLX) | 5.45 / 3.29 | 2.68 / 1.68 | 2.81 / 1.66 | 3.53 / 1.95 | **3.62 / 2.15** |
| CrispASR cohere-2.0 Q5_K | 6.87 / 1.97 | 6.52 / 4.00 | 5.08 / 2.05 | 6.59 / 3.86 | 6.27 / 2.97 |
| whisper large-v3-turbo | 8.29 / 3.20 | 5.82 / 3.50 | 5.98 / 2.64 | 6.78 / 3.21 | 6.72 / 3.14 |
| CrispASR cohere-2.0-nano Q8_0 | 7.35 / 3.15 | 8.73 / 4.94 | 5.35 / 2.58 | 6.40 / 3.62 | 6.96 / 3.57 |

**Cohere 2B and Whisper are level on German conversation.** Cohere is ahead
on three passages and behind on the video call. The means differ by half a
point of word error and 0.2 points of character error, less than a passage
this size resolves. Nano is level with both. **Voxtral is ahead of all three by
a factor of almost two** on the other three passages, and ahead by word error
on the hard one. That needs its caveat: the video call is a corrected Voxtral draft, and how the
drafts of the two podcast passages were made is not recorded. On the hard
passage, whose reference is not known to favour anyone, the gap is smallest,
and by character error Cohere 2B is ahead there.

Whisper `fast` on podcast A shows why Whisper needs its guards. Halfway
through it repeats "das ist ja cool" four times and then writes a line of
Cyrillic, Chinese and Hebrew. That is 95 insertions, 12.69 % word error
against 5.98 % for `precise` on the same audio. noScribe runs Whisper with a VAD
filter, which this measurement left off.

### English meetings: AMI, word-timed

The German references leave three questions open: whether a reference drafted
by Voxtral flatters it, whether the fillers Cohere writes in `verbatim` are
real, and whether the word times are right. AMI answers all three. Four
Mix-Headset meetings (17–39 minutes, 2 801 to 7 962 words) come with an
annotation of every word and its start time, made by hand and independent of
any engine. Scored against all speakers' words in time order. "No fillers"
strikes the hesitations (`um`, `uh`, `mm`, …) from both sides, so an engine
that leaves them out by design is not charged for it.

| Meeting | Engine | WER | no fillers | fillers found | start error median | ≤100 ms |
|---|---|---:|---:|---:|---:|---:|
| ES2004a | Cohere 2B Q5_K, verbatim | **20.92** | **18.76** | 50 / 141 | **10 ms** | **95.9 %** |
| | Cohere Nano Q8_0, verbatim | 21.21 | 19.06 | 55 / 141 | 10 ms | 95.2 % |
| | Voxtral MLX, 416-s passes (M4) | 26.88 | 23.23 | 4 / 141 | 61 ms | 80.5 % |
| | Voxtral MLX, 600-s passes (M1 Max, 2026-09) | 26.20 | 22.56 | 5 / 141 | 65 ms | 72.8 % |
| | CrispASR Voxtral Q8_0, patched ¶, one pass (M4) | 26.53 | 22.89 | 5 / 141 | — | — |
| | Whisper large-v3-turbo, disfluencies on (M1 Max, 2026-09) | 29.81 | 26.62 | 12 / 141 | 40 ms | 76.5 % |
| EN2002a | Cohere 2B Q5_K, verbatim | **29.82** | **28.69** | 93 / 258 | **10 ms** | **93.9 %** |
| | Cohere Nano Q8_0, verbatim | 30.06 | 29.05 | 102 / 258 | 10 ms | 94.0 % |
| | Voxtral MLX, 416-s passes (M4) | 36.99 | 35.22 | 15 / 258 | 57 ms | 80.0 % |
| | Voxtral MLX, 600-s passes (M1 Max, 2026-09) | 36.27 | 34.49 | 18 / 258 | 69 ms | 64.1 % |
| | Whisper large-v3-turbo, disfluencies on | 36.44 | 35.05 | 45 / 258 | 40 ms | 74.9 % |
| ES2004b | Cohere 2B Q5_K, verbatim | 18.03 | 16.51 | 176 / 344 | **10 ms** | 96.8 % |
| | Cohere Nano Q8_0, verbatim | **17.77** | **16.26** | 178 / 344 | 10 ms | **97.0 %** |
| | Voxtral MLX, 416-s passes (M4) | 23.21 | 19.63 | 8 / 344 | 57 ms | 84.6 % |
| | Voxtral MLX, 600-s passes (M1 Max, 2026-09) | 23.03 | 19.44 | 6 / 344 | 55 ms | 80.3 % |
| | Whisper large-v3-turbo, disfluencies on | 24.30 | 21.57 | 65 / 344 | 45 ms | 76.0 % |
| IS1009b | Cohere 2B Q5_K, verbatim | **18.85** | **16.36** | 215 / 429 | **10 ms** | **96.8 %** |
| | Cohere Nano Q8_0, verbatim | 19.01 | 16.59 | 217 / 429 | 10 ms | 96.5 % |
| | Voxtral MLX, 416-s passes (M4) | 25.45 | 20.30 | 3 / 429 | 58 ms | 83.0 % |
| | Voxtral MLX, 600-s passes (M1 Max, 2026-09) | 25.11 | 19.96 | 7 / 429 | 60 ms | 81.3 % |
| | Whisper large-v3-turbo, disfluencies on | 22.89 | 19.49 | 143 / 429 | 50 ms | 73.5 % |

On ES2004b and IS1009b the first M4 run of the MLX engine stopped with a Metal
GPU timeout (`kIOGPUCommandBufferCallbackErrorTimeout`). Xcode and a simulator
were open beside it, and 13 of 14 GB of swap were in use. Rerun on a quiet
machine, both finished. That says nothing against the engine, only that a
16 GB Mac under that load is too tight for it. Cohere at 2–2.5 GB ran through the same hours untouched.

On English meetings **Cohere wins every column, on every meeting.** It is
ahead with the fillers struck as well, by 3–6 points against Voxtral and
Whisper alike. It finds 35–50 % of the annotated hesitations and writes few
that are not there (54 written for 50 found on ES2004a, 271 for 215 on
IS1009b). Voxtral finds 1–7 %; that is by design, since it transcribes
clean. Half of Cohere's word starts are
within 10 ms of the annotation and 94–97 % within 100 ms. Voxtral's forced
alignment manages 80–85 % today (64–81 % in September), Whisper's 73–77 %. The deletions dominate every
engine's errors (overlapping speech in a single mix), which is why the absolute
figures are high.

So Voxtral's lead is German conversation, not speech recognition in general:
on English meetings it is behind Cohere, and roughly level with Whisper: ahead
on two meetings, level on one, behind on one.

**Pass length and machine do not move the result.** Voxtral at 600-s passes on
the M1 Max (September) and at 416-s passes on the M4 (today) differ by 0.2 to
0.7 points on all four meetings. Part of that is the engine's changes since
September, which also made its timing better.

### Voxtral through CrispASR: the recognition holds, the speed needs a patch

| | hard WER / CER | video call WER / CER | Speed (M4) | Peak |
|---|---:|---:|---:|---:|
| voxtral-mini-8bit, MLX (this fork) | 5.45 / 3.29 | 2.68 / 1.68 | 2.4x / 2.2x | 7.0–7.9 GB |
| CrispASR Voxtral Q8_0, v0.8.58 | 4.98 / 3.83 | 1.28 / 0.81 § | 0.38x / 0.17x | 5.2 GB |
| CrispASR Voxtral Q8_0, patched | 4.98 / 3.83 | 1.28 / 0.81 § | 2.36x / 2.56x | 5.2 GB |
| CrispASR Voxtral Q4_K, v0.8.58 | 8.29 / 7.42 | — | 0.31x | 2.8 GB |

**The recognition holds.** On the hard passage CrispASR's Q8_0 writes exactly
what transcribe.cpp's Q8_0 wrote: the same 10 substitutions, 10 deletions and
1 insertion. That is the same model behind both, and level with the MLX
engine. The video call's 1.28 % is § in the table above. The reference was
corrected from a draft made under mlx-voxtral 0.0.5, which took the clamp
floor from each 30-s block's own maximum. CrispASR does the same
(`GlobalClipMax`, computed per 30-s window), so it reproduces the draft's
conditions. `voxtral-mel-clamp-floor.md` §8 measured per-block against
whole-file at ±0.24 points on FLEURS, so the per-block floor itself buys
nothing. Q4_K loses badly, as 4-bit affine did under MLX (8.06 / 6.05): 18
deletions against 10.

**The speed needs a patch.** Released v0.8.58 ran at 0.38x on a 2-minute
passage and 0.17x on a 5-minute one, with the GPU fully busy, and a 17.5-minute
AMI meeting did not finish in 90 minutes. The cost grew faster than the audio:
30 s took 18 s, 60 s took 54 s, 120 s took 315 s and 300 s took 1765 s. The
same GGUF runs at 7x in transcribe.cpp on an M1 Max.

Timing the stages separately put almost all of it in the decoder's token
steps. Encoder and prefill took 6–7 s each for 120 s of audio; a token step
cost 244 ms over 60 s of audio and about 460 ms over 120 s, against some 30 ms
expected for a 3B model at 8 bit on this chip. The cause is in the attention
(`core_attn::kv_self_attn`, `GQA_MANUAL_CONT` for Voxtral). Voxtral's decoder
has 32 query heads and 8 key/value heads. Before every step's flash attention
the helper repeated each KV head four times and copied the result into a new
tensor. That copied the whole cache history of all 30 layers once per token,
so each step grew with everything decoded before it.

The patch (`docs/scripts/engines/crispasr-voxtral-fa-kv-view.patch`, 14
lines against v0.8.58) does two things. It switches Voxtral to `GQA_NATIVE`, since
`flash_attn_ext` handles grouped heads itself. It also adds an opt-in
`fa_view_kv` that hands the strided cache views to flash attention, as the
existing `eager_view_kv` already does for the eager path. Each half alone
was measured:

| 120-s hard passage, M4, Q8_0 | ms per token | total |
|---|---:|---:|
| v0.8.58 | ≈460 | 315 s |
| `GQA_NATIVE` only | 120–131 | 93–101 s |
| `GQA_NATIVE` + `fa_view_kv` | 49–53 | 49–51 s |

The transcripts are byte-identical across all arms, on the hard passage and
on 60 s of the video call. CrispASR's own opt-in step-graph cache
(`CRISPASR_VOXTRAL_STEP_CACHE=1`) leaves the copy in place: 190 against 244 ms
per token on those 60 s. Patched, the hard passage runs at 2.36x and 300 s
of the video call at 2.56x, model load included. That is level with the MLX
engine on the same M4 (2.4x / 2.2x). The 17.5-minute ES2004a meeting, which
had not finished in 90 minutes, now runs in one pass at 2.5x. It scores 26.53 %
WER, between the MLX engine's 416-s (26.88) and 600-s passes (26.20).

What remains is close to what the M4 can do. Profiled per Metal operation
(`CRISPASR_METAL_PROFILE=1` and `=2`, CrispASR main `a9a1a05`, 2026-12-14, a
quiet machine):

* A decode step is 933 graph nodes, 40 ms of GPU time and 1.3 ms of host
  encoding over 60 s of audio. Matrix products take 91 % of it and flash
  attention 4.5 %. They read 3.84 GB of Q8_0 weights per token (decoder 3.41,
  output layer 0.43), which is 95 GB/s, about 80 % of the M4's memory
  bandwidth. Little is left to win in code; only a smaller quantisation would
  read less. Q4_K loses too much (above), and Q5_K or Q6_K are not published.
* Prefill for 300 s (3 758 tokens) takes 11–12 s, 77 % of it matrix products
  at about 2.6 TFLOPS, some 60 % of the GPU's peak, and 16 % attention.
* The encoder takes 1.0–1.1 s per 30-s window, about the same efficiency.

On the same day the 300-s video call ran in 88 s with model load (3.4x,
5.2 GB peak). The MLX engine took 108 s on the same file without its load
(2.78x, 7.9 GB), still decoding in float32; fed its features in bf16 since
2026-12-15, it matches CrispASR's time per token (`VOXTRAL.md`). The text is unchanged (1.28 / 0.81 %). The 2.56x above was
measured on 2026-12-10 with an older build and a busier machine.
On the CPU (8 threads) a step drops from 116 to 64 ms over 60 s of audio,
output byte-identical too. CrispASR merged the fix as pull request 647
(2026-12-10, `8f36237`), as the option `CRISPASR_VOXTRAL_VIEW_KV`, and the
maintainer measured CUDA the same day (`caab564`): on an NVIDIA L4, Q4_K, a
121-s English clip went from 30.8 to 17.4 s (7x realtime), byte-identical. It
is on by default for Metal, CUDA and the CPU on Apple, opt-in on Vulkan and
x86 CPUs. The
first release with it is the one after v0.8.58; the patch here is the
earlier, unconditional form, needed only to reproduce these numbers on
v0.8.58.

**Silence: the model's fault, not the runtime's.** On 30 s of digital silence
CrispASR's Voxtral writes a whole German sentence about a town's inhabitants.
That looked like a runtime defect, so the same file went through this fork's
MLX engine and through the bare model. Both write the identical sentence.
Voxtral itself does it: 5 s and 30 s of digital silence, and white noise at
−60 and −40 dBFS, all produce fluent invented text. That is a German sentence
with `de` and a Spanish or English one without a language; at −60 dBFS it is
a chatbot's refusal. Cohere 2.0 returns nothing on the same kinds of input:
30 s of silence, noise at −60 and −40 dBFS (see its section). The diarization
does not catch it: main.py writes a sentence no speaker turn covers under the
previous speaker, and whole noScribe jobs did end transcripts with invented
text after a long silent or noisy stretch. The fork's engine now drops what the
diarization and the level both call silence; the measurement is in the comment
above `NO_SPEECH_PAD_SEC` in `noScribe/voxtral_engine.py`. CrispASR's Voxtral
has no such guard.

Three gaps remain that matter to an engine for interviews, the same as in
transcribe.cpp:

* No loop defence on the decoder. Long audio is decoded in one context
  (embeddings of all 30-s windows concatenated); the only limit is a token
  budget of `max(512, 8 × seconds)`. The C API offers a frequency penalty, not
  the logits hook our loop breaker needs.
* Word times only through a separate CTC aligner (`-am auto`), not from
  Voxtral itself.
* Speed, without the patch above.

### What it would mean for noScribe

* **Cohere 2.0 through CrispASR is a sound cross-platform engine.** It matches
  transformers at Q5_K and runs at 23–28x on Metal and 4–5x on a CPU, at
  2 GB. It times words to 10 ms and writes real fillers. It is level with
  Whisper on German conversation and ahead of it on English meetings and
  FLEURS. Measured on Apple Silicon only; CUDA and x86 CPUs were not available
  here.
* **It does not replace Voxtral where Voxtral runs.** On German conversation
  Voxtral keeps a lead of almost a factor of two over Cohere, with the
  provenance caveat above. CrispASR's Voxtral could bring that lead to other
  platforms: with the patch above it is as fast as the MLX engine on Apple
  Silicon and recognises as well. What it lacks is what makes the MLX engine
  safe on long interviews: the loop defence, the silence guard, and word times
  from the model itself. On CUDA it runs at about 7x realtime (the maintainer's
  L4 measurement), not measured here. On Apple Silicon
  the MLX engine stays for now.
* **Whisper is still needed for languages.** Cohere 2.0 and Voxtral together
  cover 15 of the 57 languages noScribe offers; the other 42 have only Whisper.
  On the measured languages Whisper has no quality advantage left, but it
  still has the coverage. CrispASR keeps whisper.cpp's Whisper path, which would put all
  three models in one runtime; that was not measured.
* **Dependency risk.** One maintainer, a nine-month-old project, its own ggml
  fork, and its own wheel index for CUDA and Vulkan. The models are
  conversions from the maintainer's own Hub account. Then there is a surface of 150 backends, half of them
  speech synthesis, which noScribe would carry without using. Each of these is
  manageable, but together they decide whether to build on CrispASR or to take
  the C API of one model at a time.

## CrisperWhisper 2.0 — the fillers are real, the recognition is not

`nyralabs/CrisperWhisper2.0_large` (2026-11), raised in kaixxx/noScribe's
issue tracker as a candidate for transcripts that must keep every filler. A
Whisper fine-tune with an explicit style switch: **verbatim** writes fillers and
vocal sounds as tags (`[um]`, `[uh]`, `[laughter]`, `[throatclearing]`) and
cut-off words as `d-`, `wollen-`; **intended** writes the cleaned text. Word
timestamps come from supervised cross-attention. Measured through the
library's pure-PyTorch backend on MPS (the CTranslate2 backend with speculative
decoding is NVIDIA-only), float16, `language="de"`; tags and cut-offs are
stripped and counted before scoring.

**Verbatim does what it says.** On the video call it marks 17 fillers, six
laughs, three throat-clearings and 24 cut-off words — material that Voxtral
smooths away and the references only partly keep. On the hard passage it finds
one filler, two laughs and three cut-offs.

**Around 10 % word error in both modes, on both conversations** — two to four
times Voxtral under today's percentile floor (5.45 % / 2.68 %, re-run the same day), and behind whisper-fast on the hard passage. It is not the
verbatim style: with digits for number words, `hab` = `habe` and immediate
repetitions merged, the video call still scores 9.66 % (10.83 % raw) and the
hard passage does not move at all. What is left are ordinary mishearings, and
the ones that matter for interviews: a medical term turned into a brand-like
word, two others split phonetically, *scheißegal* heard as *heißt egal*, German
brand names in English spelling, and on the video call one invented
half-sentence in place of four real words.

**Intended removes content, not only fillers.** Its 45 deletions on the video
call and 18 on the hard passage include real words (*also*, *sehr*,
*scheißegal*) and a whole spoken aside. That rules the mode out for interview
work, whatever its score.

**Slower than Voxtral, and harder to run.** In the same session and on the same
two clips, Voxtral ran at 2.5–2.9x realtime and CrisperWhisper at 1.2–1.9x,
cold and warm (the machine was slow that day, so only the ratio counts; FLEURS
ran at 3.5x). Two obstacles for a plugin: transformers 5.23.0 breaks its
generation — `_StopCheck.finish()` iterates `cache.layers`, which an
`EncoderDecoderCache` does not have — and the measurement patched that loop in
a throwaway venv (it only resets a memory flag, so output is unaffected); and
**the weights and every transcript they produce are licensed for
non-commercial research only** (the inference code is MIT), so noScribe could
neither ship the model nor make it a default.

Not adopted. If verbatim transcription is ever wanted, the cheaper experiment
is the library's `verbatimize()`: it takes audio plus an existing clean
transcript and inserts only the disfluencies it hears, so Voxtral would keep
the words. Same licence, though.

## Voxtral-Mini-4B-Realtime — ruled out on the vendor's own numbers

The streaming **Voxtral-Mini-4B-Realtime** model (Awni Hannun's
[voxmlx](https://github.com/awni/voxmlx) runs it with a bounded rotating KV
cache) was considered as a low-memory option, then ruled out on Mistral's own
published figures: on German FLEURS it scores 6.19 % WER at its 480 ms setting
and 4.15 % even at 2.4 s delay — worse than the offline Voxtral Mini 3B
(3.54 %), a smaller model. The causal/streaming architecture trades look-ahead
for latency, and on hard conversational audio the gap would only widen. Its
advantages — sub-500 ms latency, bounded memory — are irrelevant to offline file
transcription.

**`voxtral-mini-2602` ("Transcribe 2")** is ruled out for a different reason:
still API-only, and therefore unusable for confidential interviews.

## What the Open ASR Leaderboard says (German tab, checked 2026-08-20)

The leaderboard has a German tab fed by `hf-audio/multilingual_evals`
(`multilingual_de.csv`) — an independent check on everything above. Ranked by
FLEURS German WER, Common Voice alongside:

| Model | FLEURS | MCV | RTFx |
|---|---:|---:|---:|
| microsoft/azure-speech-06-2026 *(API)* | 1.93 | 1.88 | — |
| elevenlabs/scribe_v2 *(API)* | 2.30 | 2.19 | — |
| assemblyai/universal-3-pro *(API)* | 2.42 | 2.76 | — |
| reson8/resonant-1 *(API)* | 2.56 | 3.01 | — |
| **mistralai/Voxtral-Small-24B-2507** | **2.61** | 3.19 | 83 |
| openai/whisper-large-v3 | 3.20 | 4.79 | 328 |
| CohereLabs/cohere-transcribe-03-2026 | 3.33 | **2.87** | 607 |
| Qwen/Qwen3-ASR-1.7B-hf | 3.35 | 4.60 | 369 |
| nvidia/canary-1b-v2 | 3.43 | 4.69 | 1308 |
| **mistralai/Voxtral-Mini-3B-2507** | **3.64** | 5.29 | 150 |
| microsoft/Phi-4-multimodal-instruct | 3.99 | 4.25 | 123 |
| nvidia/parakeet-tdt-0.6b-v3 | 4.16 | 4.07 | 3363 |
| microsoft/VibeVoice-ASR-HF | 7.44 | 20.97 | 114 |

**Voxtral-Small is the best open-weight model on German here.** Everything above
it reports no RTFx, which on this leaderboard marks a proprietary API. The engine
this project settled on is not a compromise pick; it is the top of the open field
for this language.

It also cross-checks the harness, though not perfectly. The broad ordering on
FLEURS matches ours — Qwen3-ASR ahead of Voxtral-Mini, VibeVoice far behind —
but Parakeet is one place *behind* Voxtral-Mini there while our own run has the
two tied at 4.81 %, and the absolute values differ by more than normalisation
alone would explain: Voxtral-Mini 3.64 against our 4.81, Cohere 3.33 against our
4.55, both more than a point apart, while Qwen (0.61) and Parakeet (0.65) sit
close. Our 4-bit Voxtral-Small scores 2.82 against the leaderboard's 2.61 for
the unquantised model, so the quantisation costs about 0.2 points on clean
audio, which is the same story the build sweeps tell.

**`CohereLabs/cohere-transcribe-03-2026` was the one candidate the table added
that we had not seen** — best Common Voice German of any open model listed at
2.87, ahead of Voxtral-Small's 3.19, and best open model outright on the English
long-form tab. It has since been measured; see above, and note how little the
leaderboard predicted: two Common Voice points ahead of Voxtral-Small, and a
factor of five behind Voxtral-Mini on a real conversation. The long-form tab is
**English only**, so it says nothing about German conversation — the gap this
project keeps running into has no public benchmark at all.

## Surveyed, not measured

Scaling up within Parakeet's own family does not help: `parakeet-tdt-1.1b` and
`canary-qwen-2.5b` are English-only. `nvidia/canary-1b-v2` is the real step up —
25 languages, CC-BY-4.0, 4.40 % against Parakeet's 5.04 % on NVIDIA's own FLEURS
German figure — but it is an attention encoder-decoder rather than a transducer,
so it gives back the structural guarantees that made the family interesting, and
0.6 FLEURS points say nothing about conversational audio.
`OpenMOSS-Team/MOSS-Transcribe-Diarize` does VibeVoice's joint trick and is more
popular, but supports only Chinese and English.

Inside mlx-audio, two German-capable ASR models are unmeasured: `canary` and
`granite_speech` (`nemotron_asr` is measured above). The rest of its
`stt/models/` carry no German at all, and `mega_asr` is a router over Qwen3-ASR
rather than a model. After eight comparisons the pattern is stable enough to
predict the outcome: these models tie on FLEURS and lose on real conversation.

## Reproducing

```bash
# Parakeet (needs `pip install parakeet-mlx`, which is NOT in the requirements --
# it pulls only dacite on top of what is already installed, and the pinned mlx
# satisfies its floor, so it can be added and removed without disturbing the
# pinned Voxtral stack)
python docs/scripts/engines/parakeet_wer.py ref \
    Audiotest2/referenz/hart_780-900_REFERENZ.txt \
    Audiotest2/referenz/hart_780-900.wav 5      # trailing 5 = beam width
python docs/scripts/engines/parakeet_wer.py fleurs 100

# Nemotron 3.5 ASR (needs mlx-audio from git main -- nemotron_asr came after the
# 0.5.5 release -- and it wanted mlx 0.32.2 when 0.32.1 was pinned, so use
# a throwaway venv, not this one). arm = language[@right context]: de-DE is
# 1120 ms chunks, de-DE@6 560 ms; auto and en-US for the cross-checks
python docs/scripts/engines/nemotron_asr_wer.py ref \
    Audiotest2/referenz/hart_780-900_REFERENZ.txt \
    Audiotest2/referenz/hart_780-900.wav de-DE
python docs/scripts/engines/nemotron_asr_wer.py fleurs 100 de-DE

# Qwen3-ASR (no extra dependency -- transformers 5.13+ has it)
python docs/scripts/engines/qwen_asr_wer.py ref \
    Audiotest2/referenz/hart_780-900_REFERENZ.txt \
    Audiotest2/referenz/hart_780-900.wav chunk60
python docs/scripts/engines/qwen_asr_wer.py ref \
    Audiotest2/referenz/hart_780-900_REFERENZ.txt \
    Audiotest2/referenz/hart_780-900.wav "vocab:VitaFlor, Sonvita"
python docs/scripts/engines/qwen_asr_wer.py fleurs 100

# VibeVoice-ASR: same yardsticks, plus its own diarization
python docs/scripts/engines/vibevoice_wer.py ref \
    Audiotest2/referenz/hart_780-900_REFERENZ.txt \
    Audiotest2/referenz/hart_780-900.wav
python docs/scripts/engines/vibevoice_wer.py fleurs 100

# Cohere Transcribe (gated repo -- accept on the model page first; its Xet
# transfer is broken, so HF_HUB_DISABLE_XET=1 for the download)
python docs/scripts/engines/cohere_asr_wer.py tokens
python docs/scripts/engines/cohere_asr_wer.py ref \
    Audiotest2/referenz/hart_780-900_REFERENZ.txt \
    Audiotest2/referenz/hart_780-900.wav plain
python docs/scripts/engines/cohere_asr_wer.py fleurs 100

# Cohere Transcribe 2.0 (not gated; needs transformers 5.27, which the venv does
# not pin -- put it in front instead of upgrading). arm = mode[@size][@language]
pip install --no-deps --target /tmp/tf527 transformers==5.27.0
PYTHONPATH=/tmp/tf527 python docs/scripts/engines/cohere2_asr_wer.py ref \
    Audiotest2/referenz/hart_780-900_REFERENZ.txt \
    Audiotest2/referenz/hart_780-900.wav clean@2b
PYTHONPATH=/tmp/tf527 python docs/scripts/engines/cohere2_asr_wer.py times \
    Audiotest2/referenz/hart_780-900.wav clean@nano
PYTHONPATH=/tmp/tf527 python docs/scripts/engines/cohere2_asr_wer.py silence clean@2b@auto
PYTHONPATH=/tmp/tf527 python docs/scripts/engines/cohere2_asr_wer.py fleurs 100 clean@nano

# CrisperWhisper 2.0 (throwaway venv: crisperwhisper[transformers] brings its
# own torch; under transformers 5.23.0 its generate() fails in
# _StopCheck.finish() on EncoderDecoderCache.layers -- see the section above).
# arm = mode[@size], intended or verbatim, large/medium/turbo/small
benchmarks-local/crisper-venv/bin/python3 docs/scripts/engines/crisperwhisper_wer.py ref \
    Audiotest2/referenz/hart_780-900_REFERENZ.txt \
    Audiotest2/referenz/hart_780-900.wav verbatim
benchmarks-local/crisper-venv/bin/python3 docs/scripts/engines/crisperwhisper_wer.py fleurs 100 intended

# transcribe.cpp (build it first; audio must already be 16 kHz mono WAV)
python docs/scripts/engines/transcribe_cpp_wer.py \
    <transcribe-cli> <Voxtral-Mini-3B-2507-Q8_0.gguf> \
    Audiotest2/referenz/hart_780-900_REFERENZ.txt \
    Audiotest2/referenz/hart_780-900.wav --lang de

# CrispASR (build it: git clone --recurse-submodules, then cmake -B build
# -DCMAKE_BUILD_TYPE=Release && cmake --build build -j; Metal is on by default
# on macOS). GGUFs from the Hub: cstr/cohere-transcribe-2.0-GGUF,
# cstr/cohere-transcribe-2.0-nano-GGUF, cstr/voxtral-mini-3b-2507-GGUF
python docs/scripts/engines/crispasr_wer.py ref <crispasr> <cohere-transcribe-2-q5_k.gguf> \
    Audiotest2/referenz/hart_780-900_REFERENZ.txt \
    Audiotest2/referenz/hart_780-900.wav [--mode verbatim] [--cpu]
python docs/scripts/engines/crispasr_wer.py fleurs <crispasr> <gguf> 100
# Voxtral at MLX speed: any CrispASR after v0.8.58 (8f36237), or on v0.8.58
# git apply docs/scripts/engines/crispasr-voxtral-fa-kv-view.patch before building
# AMI Mix-Headset meeting from benchmarks-local/ami (or AMI_DIR); cohere in verbatim
python docs/scripts/engines/crispasr_wer.py ami <crispasr> <gguf> ES2004a
# the same scoring for words another engine wrote ([{"word","start"}, ...])
python docs/scripts/engines/crispasr_wer.py amiscore ES2004a words.json "label"
# Whisper as noScribe ships it, with Voxtral on the same passage
python docs/scripts/whisper_vs_voxtral.py \
    Audiotest2/referenz/hart_780-900_REFERENZ.txt \
    Audiotest2/referenz/hart_780-900.wav
```

Start `venv/bin/python3`, not `python`.
