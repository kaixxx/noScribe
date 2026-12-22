"""Shared audio and device preparation for diarization workers."""

import os
import platform

if platform.system() == "Darwin" and platform.machine() == "x86_64":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # temp workaround for iomp5 dup

def load_waveform(audio_file):
    """Load the converted WAV as a (channels, frames) float32 tensor and sample rate."""
    # Both imports are deferred so this module stays stdlib-only at import
    # time, as the CrispASR worker does. For torch that is load-bearing beyond
    # tidiness: the OMP/MKL environment above must be set before torch pulls in
    # OpenMP, and main.py imports this module in the GUI process just to reach
    # the entrypoint.
    import soundfile
    import torch
    try:
        data, sample_rate = soundfile.read(audio_file, dtype="float32", always_2d=True)
    except RuntimeError as e:
        # libsndfile funnels every open failure through one exception type and
        # only the code tells them apart, so a locked or unreadable file must
        # not be reported as a format problem. (RuntimeError rather than
        # soundfile.LibsndfileError: the latter only exists from soundfile
        # 0.11, and it derives from RuntimeError anyway.)
        if getattr(e, "code", None) == 1:      # SF_ERR_UNRECOGNISED_FORMAT
            raise RuntimeError(
                f"Could not decode {audio_file}: not a WAV the diarization "
                f"worker can read. {e}") from e
        raise RuntimeError(f"Could not read {audio_file}: {e}") from e
    if data.shape[0] == 0:
        raise RuntimeError(
            f"{audio_file} contains no audio. Check the start and stop times.")
    # .contiguous() is a no-op for mono (the (frames, 1) transpose is already
    # contiguous); it only copies in the hypothetical multichannel case.
    return torch.from_numpy(data.T).contiguous(), sample_rate  # (ch, frames)


def select_device(requested):
    """Select the local torch device for a diarization worker."""
    import torch

    if requested not in (None, '', 'auto'):
        return requested
    system = platform.system()
    if system == 'Darwin':
        return 'mps' if torch.backends.mps.is_available() else 'cpu'
    if system in ('Windows', 'Linux'):
        try:
            return 'cuda' if torch.cuda.is_available() and torch.cuda.device_count() else 'cpu'
        except Exception:
            return 'cpu'
    raise RuntimeError(f'Unsupported platform: {system}')
