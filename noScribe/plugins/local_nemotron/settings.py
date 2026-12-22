"""Settings schema owned by the bundled Nemotron plugin."""

from dataclasses import dataclass

from ..settings import DiarizationDeviceSettings


@dataclass
class NemotronWorkerSettings(DiarizationDeviceSettings):
    pass
