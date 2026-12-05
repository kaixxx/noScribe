"""Adapter for the bundled offline Nemotron diarization model."""

from __future__ import annotations

import json
from dataclasses import asdict
from importlib import resources

from ...inference import LocalInferenceBackend
from ...models import ModelDescriptor, ModelRef
from ..manifest import PluginManifest
from .settings import NemotronWorkerSettings


def _load_manifest() -> PluginManifest:
    resource = resources.files(__package__) / "backend.json"
    with resource.open("r", encoding="utf-8") as stream:
        return PluginManifest.from_mapping(json.load(stream))


class LocalNemotronPlugin:
    def __init__(self, host: LocalInferenceBackend, *,
                 settings: NemotronWorkerSettings | None = None, settings_store=None):
        self.manifest = _load_manifest()
        self._host = host
        self.settings = settings or NemotronWorkerSettings()
        self._settings_store = settings_store
        self.settings_path = settings_store.path_for(self.manifest.id) if settings_store else None

    def list_models(self) -> list[ModelDescriptor]:
        return [
            ModelDescriptor(
                ref=ModelRef(self.manifest.id, "default"),
                display_name="Nemotron",
                engine=self.manifest.engine or "nemotron",
                capabilities=self.manifest.capabilities,
            )
        ]

    def diarize(self, request, *, on_log=None, on_progress=None, is_cancelled=None,
                device_override=None):
        from .worker import nemotron_proc_entrypoint

        callbacks = {name: callback for name, callback in (
            ("on_log", on_log), ("on_progress", on_progress), ("is_cancelled", is_cancelled))
            if callback is not None}
        args = {
            "audio_path": request.audio_path,
            "device": device_override or self.settings.device,
        }
        return self._host.run_diarization_worker(nemotron_proc_entrypoint, args, **callbacks)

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
