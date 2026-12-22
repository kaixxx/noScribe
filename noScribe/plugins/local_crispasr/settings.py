"""Settings schema owned by the local ASR plugin."""

from dataclasses import asdict, dataclass

from ..settings import settings_values, validate_device


@dataclass
class CrispASRWorkerSettings:
    device: str = "auto"
    cpu_threads: int = 4
    vad_threshold: float = 0.5
    mark_chunk_boundaries: bool = False

    def __post_init__(self):
        validate_device(self.device, {"auto", "cpu", "cuda", "vulkan", "metal"})
        if type(self.mark_chunk_boundaries) is not bool:
            raise ValueError("mark_chunk_boundaries must be a boolean.")
        if type(self.cpu_threads) is not int or self.cpu_threads <= 0:
            raise ValueError("cpu_threads must be a positive integer.")
        if (type(self.vad_threshold) not in (float, int)
                or not 0 <= self.vad_threshold <= 1):
            raise ValueError("vad_threshold must be between 0 and 1.")

    @classmethod
    def from_mapping(cls, value: dict, defaults=None):
        values = asdict(defaults) if defaults is not None else {}
        values.update(settings_values(value, {"device", "cpu_threads", "vad_threshold",
                                             "mark_chunk_boundaries"}))
        return cls(**values)
