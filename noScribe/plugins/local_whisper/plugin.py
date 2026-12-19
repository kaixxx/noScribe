"""Plugin adapter for the local transcription workers."""

from __future__ import annotations

import json
from dataclasses import asdict
from importlib import resources
from typing import Mapping

from ...inference import LocalInferenceBackend
from ...transcription import engine
from ...models import ModelDescriptor, ModelRef
from ..manifest import PluginManifest


def _load_manifest() -> PluginManifest:
    resource = resources.files(__package__) / "backend.json"
    with resource.open("r", encoding="utf-8") as stream:
        return PluginManifest.from_mapping(json.load(stream))


class LocalWhisperPlugin:
    def __init__(self, host: LocalInferenceBackend, model_paths: Mapping[str, str], *, settings_store=None):
        self.manifest = _load_manifest()
        self._host = host
        self._model_paths = dict(model_paths)
        self.settings = host.whisper_settings
        self._settings_store = settings_store
        self.settings_path = settings_store.path_for(self.manifest.id) if settings_store else None

    def register_model(self, name, path):
        self._host.register_asr_model(name, path)
        self._model_paths[name] = path

    def list_models(self) -> list[ModelDescriptor]:
        models = []
        for model_id, path in self._model_paths.items():
            backend = engine(path) or "crispasr"
            capabilities = self.manifest.capabilities
            if backend == "cohere_v2":
                capabilities = capabilities - {"multilingual"}
            elif backend not in {"crispasr", "whisper", "faster-whisper"}:
                import crispasr
                caps = crispasr.backend_capabilities(backend)
                capabilities = {"transcription"}
                if "word-timestamps" in caps:
                    capabilities.add("word_timestamps")
                if "language-detect" in caps:
                    capabilities.add("language_detection")
            models.append(ModelDescriptor(
                ref=ModelRef(self.manifest.id, model_id), display_name=model_id,
                engine=backend, capabilities=frozenset(capabilities)))
        return models

    def transcribe(self, request, **callbacks):
        return self._host.transcribe(request, **callbacks)

    def force_cpu(self) -> None:
        self._host.force_cpu("whisper")
        if self._settings_store is not None:
            values = self._settings_store.load(self.manifest.id)
            values.update(asdict(self.settings))
            self._settings_store.save(self.manifest.id, values)

    def cancel(self) -> None:
        self._host.cancel()

    def close(self) -> None:
        self._host.close()
