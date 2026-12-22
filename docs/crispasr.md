# Local transcription with CrispASR

## Install from source

Use Python 3.12 and run these commands from the repository root on Windows.

```powershell
conda create -n noScribe_crispasr python=3.12 pip
conda activate noScribe_crispasr
python -m pip install -r environments/requirements_win_cpu.txt
git lfs pull
python -m noScribe.asr_assets
python -m noScribe --help-models
python -m noScribe
```

The optional Pyannote tests also require `python -m pip install -r noScribe/plugins/local_pyannote/requirements.txt`.
For the test suite install `pytest httpx openai` with pip. The default diarization plugin in this checkout is Nemotron. Its model and PyTorch inference are unchanged.

Use the corresponding Linux or macOS arm64 requirements on those systems. The [0.8.60 wheels](https://github.com/CrispStrobe/CrispASR/releases/tag/v0.8.60) supply the native library. Linux requires glibc 2.35 or later. The macOS arm64 wheel includes Metal. The Windows CUDA requirements and Linux CUDA image select the CUDA wheel. Verify the driver and required GPU runtime libraries on a clean target machine before release. For a Vulkan build on Windows or x86-64 Linux, replace the CPU wheel in the build environment before freezing.

```sh
python -m pip install --only-binary=:all: --extra-index-url https://crispstrobe.github.io/CrispASR/whl/vulkan/ "crispasr==0.8.60+vulkan"
```

Build with `python -m PyInstaller pyinstaller/noScribe_win.spec` or the corresponding platform spec. The specs verify each bundled weight and collect only the named files, licenses and wheel libraries. Old CTranslate2 files can remain on disk. A CPU wheel cannot use CUDA or Vulkan. Distribute the matching frozen build. No compiler is needed on the target. Intel macOS lacks a corresponding tested wheel and needs a separate native build.

## Models and offline operation

| Menu | Weight | Decoding |
|---|---|---|
| fast (Cohere nano) | [Cohere Transcribe 2 Nano Q8_0](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF) | Greedy, including upstream loop recovery |
| precise (Cohere 2b) | [Cohere Transcribe 2 Q5_K](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF) | Beam 5 |
| more languages (Whisper) | [Whisper large-v3-turbo GGML](https://huggingface.co/ggerganov/whisper.cpp) | Unquantized distribution, beam 5 |

These are display names. Model IDs (`fast`, `precise`, `Whisper - more languages`),
file locations and server references remain unchanged. Loading desktop config
normalizes old built-in selections to their `local-crispasr:<model>` references,
including known `local-whisper` selections. The former `last_whisper_model`
key becomes `last_transcription_model`. Desktop startup persists migrated
settings after backing up the original config; see the
[desktop settings migration](../noScribe/plugins/README.md#migrating-desktop-settings-from-version-08).
Custom and remote selections are preserved.

`noScribe/asr_assets.py` pins the Hugging Face revisions and SHA-256 digests. Both Cohere weights (Apache-2.0) and [Silero VAD 6.3](https://huggingface.co/cstr/silero-vad-GGUF) (MIT) live under `models/`. CrispASR ships its MIT license and third-party notices with its wheel. Review the [Whisper license](https://github.com/openai/whisper/blob/main/LICENSE) and individual custom model terms before redistribution.

The desktop asks before downloading Whisper (1.63 GB) on explicit selection. Only a verified file becomes visible under the user configuration directory's `whisper_models` folder. CLI and server never initiate that download. For an offline install, copy the verified file into that folder or the server model directory. Use `--help-models` for the installed IDs. CrispASR uses plugin ID `local-crispasr`; CTranslate2 models use `local-faster-whisper`. Local ASR reads disk only. Selecting an existing remote server still uploads audio to that server.

Put additional GGUF files or Whisper GGML binaries directly in the model directory or one primary model per named subdirectory and restart. Registry discovery checks the installed CrispASR build and model metadata. Keep required companions together. Metadata alone cannot validate all tensor shapes or companion files. Only install trusted weights. A custom model without usable words falls back to native segment times with a log message. Those times may cover a whole 30-second input. In that case fine speaker assignment, pauses and editor anchors lose precision. Missing segment times fail the job.

## Custom faster-whisper models

Keep each self-contained CTranslate2 Whisper model in its own folder under
`whisper_models` (server setting `whisper_models_dir`). The directory name is
the model ID, e.g. `whisper_models/Interview DE/model.bin` becomes
`local-faster-whisper:Interview DE` on desktop and `local-faster-whisper/Interview DE` on the server.
Restart after copying. Run `python -m noScribe --help-models` to check discovery.

Keep the full export, including `config.json`, `tokenizer.json`, `vocabulary.json`
(or legacy `vocabulary.txt`) and any `preprocessor_config.json`. Discovery checks
the WhisperSpec header and required files. A missing tokenizer would trigger
a network lookup in faster-whisper, so incomplete folders are ignored. Use a
separate folder per model. The bundled names `fast`, `precise`, `vad` and the
official Whisper label are reserved. Give any old copies distinct names.

The application includes faster-whisper 1.2.1, CTranslate2 and the VAD runtime,
without additional Whisper weights. Keep PyAV below 19 for this decoder.
Discovery assigns CTranslate2 directories to `plugins/local_faster_whisper` and
CrispASR model files to `plugins/local_crispasr`. Each plugin owns its settings,
worker and inference policy. Both use the same job, cancellation and event protocol.
The compatibility worker keeps beam size 5, Whisper hotwords, Silero VAD,
word probabilities and automatic compute type. Device `auto` checks CUDA
through CTranslate2. Configure `auto`, `cpu` or `cuda` in
`plugin-settings/local-faster-whisper.yml`. GPU support depends on the
CTranslate2 build and installed runtime.

To test a German-capable local model, set `NOSCRIBE_TEST_CT2` to its absolute
folder path and run `python -m pytest tests/test_faster_whisper_compat.py -q`.

## Runtime and trade-offs

Cohere and Whisper now retain the uncertain end of each outer audio window.
SentenceX selects the last internal sentence boundary whose last word ends
at least ten seconds before the window's end. Only that prefix is emitted.
The next call starts at the last committed word's end and re-decodes the
remaining audio with more context. The final window emits all remaining text.
If there is no suitable sentence boundary, the worker retries up to 240 seconds.
It then prefers a word boundary with a gap of at least 300 ms, falling back to
an advancing word boundary with a warning. A window with no recognized text
advances normally. Custom backends retain their existing window policy.
CUDA recovery resumes at the last committed audio position. This is a bounded
context strategy and still depends on the accuracy of the model's word times.

For inspecting these transitions, set `mark_chunk_boundaries: true` in
`plugin-settings/local-crispasr.yml` and restart the desktop or server.
This adds `|` after each committed CrispASR window, including the final window,
in both segment text and its last word. The default is `false`.

A 400-second German interview excerpt was checked on Windows CPU with Nano
Q8_0, Cohere 2B Q5_K and Whisper large-v3-turbo. Both reported transition
problems (the 5-D-Mark record and the Waldbuehne sentence) were absent in these
runs. Word ordering, absolute times, text/word agreement and committed progress
were checked. Long recordings and the revised boundaries on CUDA still need
validation on the affected server.

The desktop ASR and diarization subprocesses have a 900-second idle deadline,
configurable as `worker_idle_timeout_seconds` in the desktop `config.yml`.
Remote workflows also have a 960-second deadline without actual inference
events, allowing the default server-side worker deadline and cleanup to finish.
HTTP keepalives keep the connection open but do not reset this
deadline. Cancellation interrupts the wait, asks the server to cancel the
job, and locally escalates from process termination to a hard kill when needed.
Server-side deadlines are configurable in the [server documentation](../noScribe/server/README.md).

On long CUDA Cohere runs, diagnose a stall using the logged start and end
of each native inference call in the file log. Hardware and model-loading
diagnostics are also written to the file log at the start of transcription
and are suppressed on window-recovery process restarts. If the suspect range
works with a fresh model session, compare a long run with the upstream options
`CRISPASR_COHERE_V2_BATCH_BEAM=0` and, separately,
`CRISPASR_COHERE_V2_TRIM=1`. The latter releases reusable arenas between calls.
Both are administrator-controlled environment variables. Their effectiveness
for a particular stall and their performance impact require a long-run test
on the affected GPU. See the [Cohere v2 runtime documentation](https://github.com/CrispStrobe/CrispASR/blob/v0.8.60/docs/architecture.md#cohere_v2).

A Windows CUDA test of the 2B model on a one-hour recording identified an
access violation in `crispasr_session_transcribe_lang` after repeated
calls, followed by a hang in `Session.close()`. Using separate OS processes
for every outer audio window completed all 21 windows on the affected server.
The normal noScribe path retains one model session per job. If a Cohere CUDA
transcription raises this access-violation exception, the child reports the
failed window's exact sample position before attempting cleanup. The parent
terminates the damaged child and resumes from the failed window in a fresh
process. That process is reused for subsequent windows until another access
violation or the end of the job. At each new failure position, the unfinished
window can be retried once.
Previously emitted segments, absolute word times, and genuine repetitions
are preserved. A second failure at the same position is reported through the
existing GPU error policy. Other failures retain the existing timeout and
error handling. This recovery requires validation on the affected CUDA host.

* The plugins own model selection, options and decoding policy on desktop and server. `LocalInferenceBackend` provides model-independent process startup, event delivery, timeouts and cleanup. CrispASR's CUDA window recovery lives in its plugin. One model instance normally serves the job. Cancellation terminates the child. Queue states, progress, segment dictionaries and structured failures use the existing protocol. The worker reports available RAM and queries GGML devices and free GPU memory. `device: auto` permits one CPU retry through the existing job logic. Use `cpu` for a hard opt-out, or `cuda`, `vulkan` or `metal` for a specific build in `plugin-settings/local-crispasr.yml`. Free VRAM is an estimate, especially on integrated graphics.
* [Cohere](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) accept Auto or ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi and zh. Auto supplies no reliable detected language code through this API. Disfluencies selects verbatim or clean. Only Whisper uses the YAML prompts, via the Whisper-specific CrispASR binding. Multilingual Whisper re-detects language per window.
* The Session API runs Cohere's own quiet-point splitting (up to 35 seconds) and CTC/word-boundary alignment. The outer read normally uses up to 180 seconds and may extend to 240 seconds when no suitable sentence boundary is found. Audio after the committed sentence is re-read in the next window. Recognition can still change around cuts. Progress follows the committed audio position. Local WAV pause analysis uses ten-minute reads. Remote compressed pause audio is still decoded as one buffer.
* Silero adjusts pauses separately. Avoid pre-filtering Cohere until an annotated comparison demonstrates a benefit for quiet speech. Whisper retains native VAD. Word times in seconds are shifted by the read offset exactly once. The existing writer adds the actual media offset of a converted clip. SentenceX uses lossless word spans. Confidence stays null because the binding can substitute 1.0 for missing probabilities.
* [Native loop handling](https://github.com/CrispStrobe/CrispASR/blob/v0.8.60/docs/validation/issue674-loops-beyond-beam5.md) can retry a suspect greedy decode at beam 5 and subdivide persistent loops. noScribe applies no repetition filter. Inspect genuine extended repetitions and false starts when validating a release.

The Windows wheel of CTranslate2 4.9.1 lacks a separate license document.
The frozen builds include the [upstream MIT notice](https://github.com/OpenNMT/CTranslate2/blob/v4.9.1/LICENSE)
from `third_party_licenses/CTranslate2-LICENSE.txt` when needed.

## Validation

```powershell
$env:NOSCRIBE_TEST_ASR = "1"
python -m pytest tests/ -q
python benchmark_crispasr.py path/to/jfk.wav --model fast --device cpu
```

The opt-in test decodes 70 seconds of the repository interview through both server models, checking word coverage, order, original positions and the transition around 35 seconds. The benchmark repeats the [11-second JFK sample](https://github.com/CrispStrobe/CrispASR/blob/v0.8.60/samples/jfk.wav) four times and compares word boundaries after subtracting known offsets.

Windows 11, Ryzen 7 6800U, integrated Radeon, four ASR threads in the direct tests. Single runs include model load. Other builds and tests were running, so these numbers are indicative.

| Sample and model | CPU | Vulkan |
|---|---:|---:|
| 44 s repeated JFK, Nano | 5.50 s | 9.61 s |
| 44 s repeated JFK, 2B | 21.99 s | untested |
| 70 s German interview, 2B | 48.69 s | 58.52 s |

Nano preserved all 88 words in the repeated sample on both devices. Maximum boundary drift relative to the first repetition was 60 ms. For 2B on CPU the same check returned 88 words with 4.7 ms mean and 30 ms maximum drift. An initial 2B run under concurrent test and build load aborted inside GGML during memory allocation. The isolated rerun succeeded. Keep memory headroom for tensors and scratch buffers in addition to the model file. On a constrained system avoid simultaneous jobs and use fast if necessary. The full 737 s German interview took 67 s via the CPU CLI with fast, explicit German, verbatim and no diarization. Its 225 VTT cues were chronological and non-overlapping. These checks measure consistency. Absolute timing accuracy needs hand-aligned references. The two 2B device runs differed in segmentation. Prefer CPU on this particular integrated GPU pending broader measurements.

The Windows CPU PyInstaller build transcribed the interview excerpt with fast in clean mode. A separate HTML run with Nemotron produced two speaker IDs, overlapping turns and a leading pause anchor from 0 to 11.95 s. The opening “Ähm” and “Äh” in the verbatim transcript were absent in clean mode. This is a spot check only. The build reported an unresolved optional Numba TBB library and no standalone license files for kernels, sentencex and tokenizers. Check the collected notices before publication. Keep the prebuilt Windows editor outside the host dependency analysis. Its older OpenSSL DLLs are incompatible with this Python runtime. The specs collect the editor at the final packaging step, plus the optional kernels JSON and the dynamically imported SciPy FFT adapter.

With faster-whisper restored, the unpacked Windows CPU application grew by
about 108 MiB (3.1%) compared with the CrispASR-only build. This includes
the PyAV version change and excludes user weights. The packaged CLI ran
the first 25 seconds of the German interview with both Cohere Nano and a
local CTranslate2 large-v3-turbo int8 export. The server test also verified
German auto-detection and timed words with probabilities for that export.

Outstanding checks include hand-aligned interview references, multi-hour and noisy audio, language switching, long natural repetitions, a real large-v3-turbo download, clean-machine GPU runtime packaging, dedicated AMD and Intel GPUs, CUDA, Linux, Docker and both macOS architectures. The Whisper binding was exercised with a separate tiny test model. No comparative WER or speedup over the old backend has been established.
