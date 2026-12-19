"""Compatibility worker for self-contained CTranslate2 Whisper directories."""
import gc
import importlib.resources as impres
import importlib.util
import os
from pathlib import Path

from .worker_errors import WorkerState


def whisper_proc_entrypoint(args: dict, q):
    state = WorkerState(q, args.get("device"))

    def status(message_id, params=None, level="info"):
        q.put(dict(type="status", level=level, message_id=message_id, params=params or {}))

    def log(message):
        q.put(dict(type="log", level="info", msg=message))

    try:
        state.update("imports")
        os.environ["HF_HUB_OFFLINE"] = "1"
        import ctranslate2
        from faster_whisper import WhisperModel
        from faster_whisper.audio import decode_audio
        from faster_whisper.vad import VadOptions
        import yaml
        from .transcription import engine

        state.update("device_selection")
        device = args.get("device") or "auto"
        if device == "auto":
            try:
                device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
            except RuntimeError as error:
                log(f"CUDA detection failed: {error}. Using CPU.")
                device = "cpu"
        elif device in ("metal", "vulkan"):
            log(f"faster-whisper does not support {device}. Using CPU.")
            device = "cpu"

        if device == "cuda" and os.name == "nt":
            # Windows CUDA builds ship cuBLAS and cuDNN next to torch.
            # Let CTranslate2 find them without importing torch in this worker.
            spec = importlib.util.find_spec("torch")
            if spec and spec.origin:
                lib = Path(spec.origin).parent / "lib"
                if lib.is_dir():
                    os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")

        state.update("model_loading", device=device)
        path = args["model_path"]
        if engine(path) != "faster-whisper":
            raise ValueError(f"Incomplete local faster-whisper model: {path}")
        model = WhisperModel(str(path), device=device, compute_type="auto",
                             cpu_threads=args.get("cpu_threads", 4), local_files_only=True)
        state.update("audio_loading", device=model.model.device)
        log(f"faster-whisper: device={state.device}, compute_type={model.model.compute_type}")
        audio_path = args["audio_path"]
        status("vad")
        vad_parameters = VadOptions(min_silence_duration_ms=500, speech_pad_ms=50,
                                    threshold=float(args.get("vad_threshold", 0.5)))
        whisper_lang = args.get("language")
        if whisper_lang == "auto":
            whisper_lang = None
        multilingual = bool(args.get("multilingual"))
        if not model.model.is_multilingual:
            if whisper_lang != "en" or multilingual:
                status("language_en_only")
            whisper_lang, multilingual = "en", False
        elif multilingual:
            whisper_lang = None

        # Detect language if requested (Auto)
        if whisper_lang is None and not multilingual:
            audio = decode_audio(
                audio_path, sampling_rate=model.feature_extractor.sampling_rate
            )
            try:
                state.update('language_detection')
                whisper_lang, language_probability, _ = model.detect_language(
                    audio, vad_filter=True, vad_parameters=vad_parameters
                )
            finally:
                del audio
                gc.collect()
            status("language_detect", {
                "lang": whisper_lang,
                "prob": f'{language_probability:.2f}',
            })

        filename = "prompt.yml" if args.get("include_disfluencies") else "prompt_nd.yml"
        with (impres.files("prompts") / filename).open(encoding="utf-8") as stream:
            prompt = yaml.safe_load(stream).get(whisper_lang, "")

        # Pass the path so VAD can release the waveform before the spectrogram.
        state.update("preprocessing")
        segments, info = model.transcribe(
            audio_path, language=whisper_lang, multilingual=multilingual,
            beam_size=5, word_timestamps=True, hotwords=prompt,
            vad_filter=True, vad_parameters=vad_parameters,
        )
        status("start_transcription")
        state.update("transcription")
        for segment in segments:
            words = [dict(word=w.word, start=w.start, end=w.end, prob=w.probability)
                     for w in segment.words or ()]
            q.put(dict(type="segment", segment=dict(start=segment.start, end=segment.end,
                                                    text=segment.text, words=words)))
            if info.duration:
                q.put(dict(type="progress", pct=min(100, 100 * segment.end / info.duration)))
        q.put(dict(type="progress", pct=100))
        q.put(dict(type="result", ok=True, info=dict(
            duration=info.duration, language=info.language,
            language_probability=info.language_probability,
            sample_rate=model.feature_extractor.sampling_rate)))
    except Exception as error:
        q.put(state.failure(error))
