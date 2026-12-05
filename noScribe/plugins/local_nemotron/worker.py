"""Offline Nemotron diarization and frame activity in the worker protocol."""

import os

from ...worker_errors import WorkerState
from ..diarization_audio import load_waveform, select_device
from ..diarization_progress import DiarizationProgress
from .assets import model_path

# The model's output frame: transformers upsamples its 80 ms encoder frames to
# the 10 ms of the spectrogram.
FRAME_S = 0.01

# The key this worker's own data travels under in DiarizationResult extensions:
# the plugin's backend ID.
EXTENSION_KEY = "local-nemotron"

FEATURES_PCT = 20
FORWARD_PCT = 95  # Leave a final step for extracting and encoding the result.


# A speaker counts as talking where the model's probability exceeds this: the
# model card's and transformers' default, and what the measurement used.
THRESHOLD = 0.5


def encode_probabilities(probabilities, columns):
    """The probability rows as JSON-compatible data: base64 of the float16 bytes,
    exactly what the worker computed (decode_probabilities restores them)."""
    import base64
    import numpy as np
    rows = np.ascontiguousarray(probabilities, dtype='<f2')
    return {"float16_base64": base64.b64encode(rows.tobytes()).decode("ascii"),
            "shape": list(rows.shape), "columns": list(columns), "frame_s": FRAME_S}


def decode_probabilities(data):
    """The numpy rows from encode_probabilities' data."""
    import base64
    import numpy as np
    rows = np.frombuffer(base64.b64decode(data["float16_base64"]), dtype='<f2')
    return rows.reshape(data["shape"])


def label(column):
    """The diarization label of the model's speaker column `column`."""
    return f"SPEAKER_{int(column):02d}"


def features(processor, audio, sample_rate, chunk_frames=60000, device="cpu", on_progress=None):
    """The model's input for a whole recording, as processor(audio) gives it, but
    computed ten minutes at a time: in one pass transformers' spectrogram took
    12.3 GB for a 4.8 h recording whose features are 0.9 GB. transformers keeps the
    one pass by design (huggingface/transformers#49090) and points to the
    processor's streaming calls, whose chunks reproduce it frame for frame; only
    the model's forward stays offline, since its streaming mode caches speakers
    differently. What is left after the last whole chunk comes from an offline call
    on the recording's end. The streaming call for a last chunk keeps the last
    valid frame since transformers 5.18 (huggingface/transformers#49167), but in
    this mode without look-ahead it still refuses an end under 416 samples and
    rounds a lone frame differently (up to 9.5e-7): on 5.18.0, 19 of 4,526 lengths
    raised and 179 differed, with chunks of 8 to 8,000 frames. Bit-identical to
    the one pass."""
    import torch
    from transformers.feature_extraction_utils import BatchFeature
    hop = processor.feature_extractor.hop_length
    valid = len(audio) // hop  # frames one pass counts as valid; it adds one more, masked
    step = chunk_frames // processor.subsampling_factor
    processor.streaming_modes = dict(processor.streaming_modes, noscribe_offline=(step, 0))
    processor.set_streaming_mode("noscribe_offline")
    if len(audio) <= processor.num_samples_first_audio_chunk:
        return processor(audio, sampling_rate=sample_rate).to(device)

    feats, done = None, 0
    start, end, first = 0, processor.num_samples_first_audio_chunk, True
    while end <= len(audio):
        part = processor(audio[start:end], sampling_rate=sample_rate, is_streaming=True,
                         is_first_audio_chunk=first).input_features
        if feats is None:
            feats = torch.empty((1, valid + 1, part.shape[2]), dtype=part.dtype, device=device)
        feats[:, done:done + part.shape[1]] = part
        done += part.shape[1]
        if on_progress:
            on_progress(done / valid)
        start = processor.audio_chunk_start(done)
        end, first = start + processor.num_samples_per_audio_chunk, False
    tail = max(0, done - 16) * hop  # on the frame grid, and far enough back for the window and pre-emphasis
    feats[:, done:valid] = processor(audio[tail:], sampling_rate=sample_rate).input_features[:, done - tail // hop:valid - tail // hop]
    feats[:, valid:] = processor.feature_extractor.padding_value
    mask = torch.zeros(feats.shape[:2], dtype=torch.long, device=device)
    mask[:, :valid] = 1
    return BatchFeature({"input_features": feats, "attention_mask": mask})


def turns(speaker_dicts):
    """transformers' [{"Start": s, "End": s, "Speaker": k}] as noScribe's turns,
    sorted by start, which the overlap assignment in main.py relies on."""
    out = [{"start": round(d["Start"] * 1000), "end": round(d["End"] * 1000),
            "label": label(d["Speaker"])} for d in speaker_dicts]
    return sorted((t for t in out if t["end"] > t["start"]), key=lambda t: (t["start"], t["end"]))


def nemotron_proc_entrypoint(args: dict, q):
    def plog(level, msg):
        try:
            q.put({"type": "log", "level": level, "msg": str(msg)})
        except Exception:
            pass

    state = WorkerState(q, args.get('device'))
    try:
        state.update('imports')
        # huggingface_hub sends usage telemetry (library, versions) with its
        # requests unless told not to, and reads this switch once, when it is
        # imported. Keep noScribe processing local, even if the parent
        # environment enables telemetry for other apps.
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        try:
            from transformers.models import nemotron3_diarization  # noqa: F401
        except ImportError:
            import transformers
            raise RuntimeError(f"Nemotron diarization needs transformers 5.18 or newer; "
                               f"this one is {transformers.__version__}") from None

        audio_file = args["audio_path"]
        if not os.path.exists(audio_file):
            raise FileNotFoundError(audio_file)
        state.update('device_selection')
        device = select_device(args.get("device", ""))

        state.update('model_loading', device=device)
        source = model_path()
        plog("info", f"Using {device}")
        with DiarizationProgress(q) as progress:
            speaker_dicts, probabilities = _diarize(source, audio_file, device, state, progress)
            result = {
                "type": "result", "ok": True, "segments": turns(speaker_dicts),
                "extensions": {EXTENSION_KEY: {"probabilities": encode_probabilities(
                    probabilities, [label(k) for k in range(probabilities.shape[1])],
                )}},
            }
            progress(100)
        q.put(result)
    except Exception as e:
        try:
            q.put(state.failure(e))
        except Exception:
            pass


def _predict_logits(model, inputs, progress):
    """Report blocks from the model's existing offline forward pass."""
    classifier = getattr(model, "classifier", None)
    chunk_length = getattr(model.config, "chunk_length", 0)
    subsampling = getattr(getattr(model.config, "audio_config", None), "subsampling_factor", 0)
    total_frames = inputs["input_features"].shape[1]
    if classifier is None or not (chunk_length and subsampling and total_frames):
        return model(**inputs).logits

    frames_per_chunk = chunk_length * subsampling
    processed_frames = 0

    def report_chunk(_module, _args, _output):
        # The offline forward calls the classifier once per block. Context and
        # cached frames are extra inputs, so use the configured block length.
        nonlocal processed_frames
        processed_frames = min(total_frames, processed_frames + frames_per_chunk)
        progress(FEATURES_PCT + (FORWARD_PCT - FEATURES_PCT) * processed_frames // total_frames)

    hook = classifier.register_forward_hook(report_chunk)
    try:
        return model(**inputs).logits
    finally:
        hook.remove()


def _diarize(source, audio_file, device, state, progress):
    """Return speaker intervals and per-frame speaker probabilities."""
    import numpy as np
    import torch
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor

    processor = AutoProcessor.from_pretrained(source, local_files_only=True)
    state.update('audio_loading')
    waveform, sample_rate = load_waveform(audio_file)
    audio = waveform[0].numpy()  # ToWav writes mono; a view, not a copy
    del waveform
    if sample_rate != processor.feature_extractor.sampling_rate:
        raise RuntimeError(f"audio at {sample_rate} Hz, the model needs "
                           f"{processor.feature_extractor.sampling_rate} Hz")
    inputs = features(processor, audio, sample_rate, device=device,
                      on_progress=lambda done: progress(done * FEATURES_PCT))
    del audio
    progress(FEATURES_PCT)
    # Loaded after the features, so it is not held through their peak.
    model = AutoModelForAudioFrameClassification.from_pretrained(
        source, local_files_only=True).to(device).eval()
    inputs = inputs.to(device, dtype=model.dtype)
    # Offline mode: the whole recording in one call, cut into chunks with a
    # speaker cache inside the model, so there is no length limit.
    state.update('diarization')
    with torch.inference_mode():
        logits = _predict_logits(model, inputs, progress)
    mask = inputs.attention_mask
    del inputs  # the whole recording's features, on the device
    speaker_dicts = processor.extract_speaker_dict(logits, mask, threshold=THRESHOLD)[0]
    probabilities = torch.sigmoid(logits[0].float()).cpu().numpy().astype(np.float16)
    return speaker_dicts, probabilities
