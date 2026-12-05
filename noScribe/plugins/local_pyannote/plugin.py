"""Adapter for the optional Pyannote worker."""

from __future__ import annotations

import json
from dataclasses import asdict
from importlib import resources

from ...inference import LocalInferenceBackend
from ...models import ModelDescriptor, ModelRef
from ..manifest import PluginManifest
from .settings import PyannoteWorkerSettings


def _load_manifest() -> PluginManifest:
    resource = resources.files(__package__) / "backend.json"
    with resource.open("r", encoding="utf-8") as stream:
        return PluginManifest.from_mapping(json.load(stream))


class LocalPyannotePlugin:
    def __init__(self, host: LocalInferenceBackend, *, settings=None, settings_store=None):
        self.manifest = _load_manifest()
        self._host = host
        self.settings = settings or PyannoteWorkerSettings()
        self._settings_store = settings_store
        self.settings_path = settings_store.path_for(self.manifest.id) if settings_store else None

    def list_models(self) -> list[ModelDescriptor]:
        return [
            ModelDescriptor(
                ref=ModelRef(self.manifest.id, "default"),
                display_name="Pyannote",
                engine=self.manifest.engine or "pyannote",
                capabilities=self.manifest.capabilities,
            )
        ]

    def diarize(self, request, *, device_override=None, **callbacks):
        from .worker import pyannote_proc_entrypoint

        args = {
            "audio_path": request.audio_path,
            "num_speakers": request.num_speakers,
            "device": device_override or self.settings.device,
            "extensions": request.extensions,
        }
        return self._host.run_diarization_worker(pyannote_proc_entrypoint, args, **callbacks)

    def force_cpu(self) -> None:
        self.settings.device = "cpu"
        if self._settings_store is not None:
            values = self._settings_store.load(self.manifest.id)
            values.update(asdict(self.settings))
            self._settings_store.save(self.manifest.id, values)

    def cancel(self) -> None:
        self._host.cancel()

    def close(self) -> None:
        self._host.close()
