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
| fast | [Cohere Transcribe 2 Nano Q8_0](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF) | Greedy, including upstream loop recovery |
| precise | [Cohere Transcribe 2 Q5_K](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF) | Beam 5 |
| Whisper - more languages | [Whisper large-v3-turbo GGML](https://huggingface.co/ggerganov/whisper.cpp) | Unquantized distribution, beam 5 |

`noScribe/asr_assets.py` pins the Hugging Face revisions and SHA-256 digests. Both Cohere weights (Apache-2.0) and [Silero VAD 6.3](https://huggingface.co/cstr/silero-vad-GGUF) (MIT) live under `models/`. CrispASR ships its MIT license and third-party notices with its wheel. Review the [Whisper license](https://github.com/openai/whisper/blob/main/LICENSE) and individual custom model terms before redistribution.

The desktop asks before downloading Whisper (1.63 GB) on explicit selection. Only a verified file becomes visible under the user configuration directory's `whisper_models` folder. CLI and server never initiate that download. For an offline install, copy the verified file into that folder or the server model directory. Use `--help-models` for the installed IDs. The historical plugin ID `local-whisper`, settings and server IDs such as `local-whisper/precise` remain stable. Local ASR reads disk only. Selecting an existing remote server still uploads audio to that server.

Put additional GGUF files or Whisper GGML binaries directly in the model directory or one primary model per named subdirectory and restart. Registry discovery checks the installed CrispASR build and model metadata. Keep required companions together. Metadata alone cannot validate all tensor shapes or companion files. Only install trusted weights. Older faster-whisper models need compatible replacements. A custom model without usable words falls back to native segment times with a log message. Those times may cover a whole 30-second input. In that case fine speaker assignment, pauses and editor anchors lose precision. Missing segment times fail the job.

## Runtime and trade-offs

* `LocalInferenceBackend` spawns the same worker on desktop and server. One model instance serves the job. Cancellation terminates the child. Queue states, progress, segment dictionaries and structured failures use the existing protocol. The worker reports available RAM and queries GGML devices and free GPU memory. `device: auto` permits one CPU retry through the existing job logic. Use `cpu` for a hard opt-out, or `cuda`, `vulkan` or `metal` for a specific build in `plugin-settings/local-whisper.yml`. Free VRAM is an estimate, especially on integrated graphics.
* [Cohere](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) accept Auto or ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi and zh. Auto supplies no reliable detected language code through this API. Disfluencies selects verbatim or clean. Only Whisper uses the YAML prompts, via the Whisper-specific CrispASR binding. Multilingual Whisper re-detects language per window.
* The Session API runs Cohere's own quiet-point splitting (up to 35 seconds) and CTC/word-boundary alignment. A separate outer read limits ASR memory to windows of at most 180 seconds, cutting at a low-energy point in the final five seconds. The windows are contiguous and disjoint. Recognition can still change around cuts. Progress and partial results arrive after each outer call. Local WAV pause analysis uses ten-minute reads. Remote compressed pause audio is still decoded as one buffer.
* Silero adjusts pauses separately. Avoid pre-filtering Cohere until an annotated comparison demonstrates a benefit for quiet speech. Whisper retains native VAD. Word times in seconds are shifted by the read offset exactly once. The existing writer adds the actual media offset of a converted clip. SentenceX uses lossless word spans. Confidence stays null because the binding can substitute 1.0 for missing probabilities.
* [Native loop handling](https://github.com/CrispStrobe/CrispASR/blob/v0.8.60/docs/validation/issue674-loops-beyond-beam5.md) can retry a suspect greedy decode at beam 5 and subdivide persistent loops. noScribe applies no repetition filter. Inspect genuine extended repetitions and false starts when validating a release.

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

Outstanding checks include hand-aligned interview references, multi-hour and noisy audio, language switching, long natural repetitions, a real large-v3-turbo download, clean-machine GPU runtime packaging, dedicated AMD and Intel GPUs, CUDA, Linux, Docker and both macOS architectures. The Whisper binding was exercised with a separate tiny test model. No comparative WER or speedup over the old backend has been established.
