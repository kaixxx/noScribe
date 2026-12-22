"""Settings schema owned by the bundled Pyannote plugin."""

from dataclasses import dataclass

from ..settings import DiarizationDeviceSettings


@dataclass
class PyannoteWorkerSettings(DiarizationDeviceSettings):
    pass
