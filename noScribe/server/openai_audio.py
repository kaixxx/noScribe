"""Decode uploads for the OpenAI-compatible endpoint to the worker PCM format."""

from pathlib import Path
from typing import Callable
import wave


OPENAI_AUDIO_SUFFIX = ".openai"
_FORMATS = "wav,mp3,mov,flac,ogg"
_SAMPLE_RATE = 16000


class InvalidTranscriptionAudio(ValueError):
    """The uploaded content is invalid or exceeds the decoded duration limit."""


def decode_transcription_audio(
    source: Path,
    target: Path,
    max_seconds: float,
    is_cancelled: Callable[[], bool],
) -> None:
    import av

    max_samples = int(max_seconds * _SAMPLE_RATE)
    sample_count = 0

    def write_frames(output, frames):
        nonlocal sample_count
        for frame in frames:
            sample_count += frame.samples
            if sample_count > max_samples:
                raise InvalidTranscriptionAudio("Audio exceeds the configured duration limit.")
            output.writeframesraw(bytes(frame.planes[0])[:frame.samples * 2])

    try:
        # A file object supplies the only input. Limit autodetection to
        # supported containers and prevent demuxers from opening other URLs.
        with source.open("rb") as stream, av.open(
            stream, mode="r",
            options={"format_whitelist": _FORMATS, "protocol_whitelist": "none"},
        ) as container:
            audio_streams = container.streams.audio
            if len(audio_streams) != 1:
                raise InvalidTranscriptionAudio("The file must contain one audio track.")
            audio = audio_streams[0]
            if container.format.name == "ogg" and audio.codec_context.name != "opus":
                raise InvalidTranscriptionAudio("The Ogg file must contain Opus audio.")

            resampler = av.AudioResampler(format="s16", layout="mono", rate=_SAMPLE_RATE)
            with wave.open(str(target), "wb") as output:
                output.setparams((1, 2, _SAMPLE_RATE, 0, "NONE", "not compressed"))
                for frame in container.decode(audio):
                    if is_cancelled():
                        return
                    write_frames(output, resampler.resample(frame))
                write_frames(output, resampler.resample(None))
    except av.error.FFmpegError as error:
        raise InvalidTranscriptionAudio("The audio could not be decoded.") from error
    if not sample_count:
        raise InvalidTranscriptionAudio("The file contains no decodable audio.")
