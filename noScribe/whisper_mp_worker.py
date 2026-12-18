"""CrispASR worker. Retain the entry point and queue ABI for existing clients."""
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

    def log(message):
        q.put(dict(type="log", level="info", msg=message))

    def status(message_id, params=None):
        q.put(dict(type="status", level="info", message_id=message_id, params=params or {}))

    try:
        state.update("imports")
        import crispasr
        import soundfile
        from .asr_runtime import RATE, configure, native_diagnostics, segments, select_device, windows

        path = Path(args["model_path"])
        requested = args.get("device") or "auto"
        state.update("device_selection")
        device = select_device(crispasr, requested, path.stat().st_size, log)
        state.update("model_loading", device=device)
        crispasr.set_gpu_backend(device)
        whisper = path.suffix.lower() == ".bin"
        with native_diagnostics(log):
            model = (crispasr.CrispASR(str(path)) if whisper else
                     crispasr.Session(str(path), n_threads=args.get("cpu_threads", 4),
                                      use_gpu=device != "cpu", verbosity=1))
        with closing(model):
            if not whisper:
                configure(model, path, args)
            log(f"CrispASR: {'whisper' if whisper else model.backend}, device={device}")
            state.update("audio_loading")
            language = args.get("language")
            with soundfile.SoundFile(args["audio_path"]) as source:
                duration = len(source) / RATE
                status("start_transcription")
                state.update("transcription")
                for offset, pcm in windows(source, 30 if args.get("multilingual") else 180):
                    if whisper:
                        language, text, words = whisper_decode(
                            model, pcm, None if args.get("multilingual") else language, args, status)
                        results = [(text, words)]
                    else:
                        results = [(s.text, s.words) for s in model.transcribe(pcm, language=language)]
                    for text, words in results:
                        for part in segments(text, words, offset, language):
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


def pause_worker(path, threshold, pipe):
    """Run Silero separately, including for remotely transcribed uploads."""
    try:
        import crispasr
        from .asr_assets import VAD_PATH
        pcm = crispasr.load_audio(str(path)).samples
        spans = crispasr.vad_segments(pcm, str(VAD_PATH), threshold=threshold, min_silence_ms=500)
        pipe.send((len(pcm) / 16000, [dict(start=round(s.start * 16000), end=round(s.end * 16000))
                                     for s in spans]))
    except Exception as error:
        pipe.send(str(error))
    finally:
        pipe.close()


def pause_boundaries(path, threshold, cancelled):
    import multiprocessing as mp
    context = mp.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(target=pause_worker, args=(path, threshold, writer))
    process.start()
    writer.close()
    try:
        with reader:
            while not reader.poll(0.2):
                if cancelled():
                    raise InterruptedError("VAD cancelled")
            result = reader.recv()
            if isinstance(result, str):
                raise RuntimeError(result)
            return result
    finally:
        process.join(timeout=0.5)
        if process.is_alive():
            process.terminate()
            process.join()
        process.close()
