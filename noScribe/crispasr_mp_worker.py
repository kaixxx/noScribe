"""CrispASR worker. Retain the entry point and queue ABI for existing clients."""
import os
from contextlib import closing
from pathlib import Path

from .worker_errors import WorkerState


def whisper_decode(model, pcm, language, args, status):
    """Use the Whisper-specific binding because Session ignores initial_prompt."""
    import importlib.resources as resources
    import yaml
    from .asr_assets import VAD_PATH
    if not language or language == "auto":
        model.transcribe_pcm(pcm[:480000], decode_options={"detect_language": True})
        language = model.detected_language
        status("language_detect", {"lang": language, "prob": "–"})
    filename = "prompt.yml" if args.get("include_disfluencies") else "prompt_nd.yml"
    with (resources.files("prompts") / filename).open(encoding="utf-8") as stream:
        prompt = yaml.safe_load(stream).get(language, "")
    # Whisper's native beam-search strategy defaults to five beams.
    words = model.transcribe_pcm(
        pcm, language=language, strategy=1, vad=True, vad_model_path=str(VAD_PATH),
        vad_threshold=args.get("vad_threshold", 0.5), vad_min_silence_ms=500,
        decode_options=dict(initial_prompt=prompt, token_timestamps=True, max_len=1,
                            split_on_word=True, n_threads=args.get("cpu_threads", 4)),
    )
    return language, "".join(word.text for word in words), words


def whisper_proc_entrypoint(args: dict, q):
    state = WorkerState(q, args.get("device"))

    def log(message, level="info"):
        q.put(dict(type="log", level=level, msg=message))

    def startup_diagnostic(message):
        if "resume_sample" not in args:
            log(message, "debug")

    def status(message_id, params=None):
        q.put(dict(type="status", level="info", message_id=message_id, params=params or {}))

    try:
        state.update("imports")
        # Otherwise Hikari can download its own VAD inside session_open.
        from .asr_assets import VAD_PATH
        os.environ["HIKARI_VAD_MODEL"] = str(VAD_PATH)
        import crispasr
        import soundfile
        from .asr_runtime import RATE, configure, native_diagnostics, segments, select_device, windows
        from .asr_boundaries import commit_prefix

        path = Path(args["model_path"])
        requested = args.get("device") or "auto"
        state.update("device_selection")
        device = select_device(crispasr, requested, path.stat().st_size, startup_diagnostic)
        state.update("model_loading", device=device)
        crispasr.set_gpu_backend(device)
        whisper = path.suffix.lower() == ".bin"
        with native_diagnostics(startup_diagnostic):
            model = (crispasr.CrispASR(str(path)) if whisper else
                     crispasr.Session(str(path), n_threads=args.get("cpu_threads", 4),
                                      use_gpu=device != "cpu", verbosity=1))
        with closing(model):
            if not whisper:
                configure(model, path, args)
            startup_diagnostic(f"CrispASR: {'whisper' if whisper else model.backend}, device={device}")
            state.update("audio_loading")
            language = args.get("language")
            multilingual = args.get("multilingual", False)
            if whisper:
                # The GGML vocabulary size is also whisper.cpp's multilingual test.
                with path.open("rb") as stream:
                    stream.seek(4)
                    if int.from_bytes(stream.read(4), "little") < 51865:
                        language, multilingual = "en", False
                        status("language_en_only")
            with soundfile.SoundFile(args["audio_path"]) as source:
                duration = len(source) / RATE
                resume_sample = args.get("resume_sample", 0)
                if not 0 <= resume_sample < len(source):
                    raise ValueError("Invalid transcription resume position")
                source.seek(resume_sample)
                if "resume_sample" not in args:
                    status("start_transcription")
                state.update("transcription")
                custom = not whisper and model.backend != "cohere_v2"
                warned = False
                previous = args.get("resume_previous", "")
                seconds = 30 if custom or multilingual else 180
                extended = False
                while source.tell() < len(source):
                    start_sample = source.tell()
                    offset, pcm = next(windows(source, 240 if extended else seconds))
                    end_sample = source.tell()
                    window_parts = []
                    window_previous = previous
                    log(f"CrispASR: decoding audio {offset:.2f}–{offset + len(pcm) / RATE:.2f} s", "debug")
                    if whisper:
                        language, text, words = whisper_decode(
                            model, pcm, None if multilingual else language, args, status)
                        results = [(text, words, None)]
                    else:
                        try:
                            results = [(s.text, s.words, s) for s in model.transcribe(pcm, language=language)]
                        except OSError as error:
                            if device != "cuda" or custom or "access violation" not in str(error).lower():
                                raise
                            # The native CUDA session may hang in close() after
                            # an access violation. Notify the parent while this
                            # window has not yet emitted any transcript segments.
                            failure = state.failure(error)
                            failure.update(classification="gpu_runtime", retry_window={
                                "sample": round(offset * RATE), "previous": previous,
                            })
                            q.put(failure)
                            return
                    for text, words, native in results:
                        if window_previous and text and not text[0].isspace() and not window_previous.isspace():
                            if language not in {"zh", "ja"} and not ("\u3000" <= text[0] <= "\u9fff"):
                                text = " " + text
                        try:
                            parts = list(segments(text, words, offset, language))
                        except ValueError:
                            if not custom or not 0 <= native.start < native.end <= len(pcm) / RATE + 0.02:
                                raise
                            if not warned:
                                log("No usable word alignment. Using native segment times only. "
                                    "Sentence splitting and speaker assignment are less precise.")
                                warned = True
                            parts = [dict(text=text, start=offset + native.start,
                                          end=offset + native.end, words=[])]
                        for part in parts:
                            window_previous = part["text"][-1]
                            window_parts.append(part)
                    if not custom:
                        window_parts, next_sample, reason = commit_prefix(
                            window_parts, start_sample, end_sample,
                            end_sample == len(source), extended, language)
                        if next_sample is None:
                            source.seek(start_sample)
                            extended = True
                            log("No safe sentence boundary. Extending the ASR window.", "debug")
                            continue
                        source.seek(next_sample)
                        if reason:
                            log(reason, "warn")
                    extended = False
                    if window_parts:
                        previous = window_parts[-1]["text"][-1]
                        if args.get("mark_chunk_boundaries", False):
                            # Optional visual marker for inspecting outer window boundaries.
                            window_parts[-1]["text"] += " |"
                            if window_parts[-1].get("words"):
                                window_parts[-1]["words"][-1]["word"] += " |"
                        for part in window_parts:
                            q.put(dict(type="segment", segment=part))
                    q.put(dict(type="progress", pct=100 * source.tell() / len(source)))
        q.put(dict(type="result", ok=True, info=dict(duration=duration, sample_rate=RATE,
                                                   language=language, language_probability=None)))
    except Exception as error:
        failure = state.failure(error)
        if (state.device in {"cuda", "metal", "vulkan"} and isinstance(error, RuntimeError)
                and state.stage in {"model_loading", "transcription"} and failure["classification"] == "other"):
            failure["classification"] = "gpu_runtime"
        q.put(failure)


def pause_worker(args, queue):
    """Run Silero separately, including for remotely transcribed uploads."""
    path, threshold = args
    try:
        import crispasr
        from .asr_assets import VAD_PATH
        import soundfile
        from .asr_runtime import RATE, windows

        chunks = []

        def detect(offset, samples):
            spans = crispasr.vad_segments(samples, str(VAD_PATH), threshold=threshold,
                                         min_silence_ms=500)
            for span in spans:
                chunks.append(dict(start=round((offset + span.start) * RATE),
                                   end=round((offset + span.end) * RATE)))
            queue.put(None)

        if Path(path).suffix.lower() == ".wav":
            with soundfile.SoundFile(path) as source:
                duration = len(source) / RATE
                for offset, samples in windows(source, 600):
                    detect(offset, samples)
        else:
            samples = crispasr.load_audio(str(path)).samples
            duration = len(samples) / RATE
            detect(0, samples)
        queue.put((duration, chunks))
    except Exception as error:
        queue.put(str(error))


def pause_boundaries(path, threshold, cancelled):
    import multiprocessing as mp
    import queue
    import time
    from .worker_channel import start_worker, stop_worker
    context = mp.get_context("spawn")
    process, channel = start_worker(context, pause_worker, (path, threshold))
    try:
        deadline = time.monotonic() + 900
        while True:
            if cancelled():
                raise InterruptedError("VAD cancelled")
            try:
                result = channel.get(timeout=0.2)
            except queue.Empty:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Pause detection did not respond for 900 seconds")
                continue
            if result is None:
                deadline = time.monotonic() + 900
                continue
            if isinstance(result, str):
                raise RuntimeError(result)
            return result
    finally:
        stop_worker(process, channel)
