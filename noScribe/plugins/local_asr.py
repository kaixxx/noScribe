"""Common adapter for local ASR plugins sharing the worker protocol."""
import json
from dataclasses import asdict
from importlib import resources

from ..inference import TranscriptionInfo
from ..models import ModelDescriptor, ModelRef
from ..worker_errors import WorkerError
from .manifest import PluginManifest


class LocalASRPlugin:
    def __init__(self, host, model_paths, *, settings, settings_store=None):
        package = self.__module__.rpartition('.')[0]
        with (resources.files(package) / 'backend.json').open(encoding='utf-8') as stream:
            self.manifest = PluginManifest.from_mapping(json.load(stream))
        self._host = host
        self._model_paths = dict(model_paths)
        self.settings = settings
        self._settings_store = settings_store
        self.settings_path = settings_store.path_for(self.manifest.id) if settings_store else None

    def register_model(self, name, path):
        self._model_paths[name] = str(path)

    def _descriptor(self, name, engine, capabilities, *, display_name=None):
        return ModelDescriptor(ref=ModelRef(self.manifest.id, name), display_name=display_name or name,
                               engine=engine, capabilities=frozenset(capabilities))

    def _worker_args(self, request, device_override):
        if request.model.backend_id != self.manifest.id:
            raise ValueError(f'Wrong backend for {request.model}')
        try:
            path = self._model_paths[request.model.model_id]
        except KeyError as error:
            raise ValueError(f'Unknown local model: {request.model}') from error
        self._host.reset_cancel()
        args = asdict(self.settings)
        args.update(model_path=str(path), device=device_override or self.settings.device,
                    audio_path=request.audio_path, language=request.language,
                    multilingual=request.multilingual, include_disfluencies=request.include_disfluencies,
                    diarization=request.diarization.to_mapping() if request.diarization is not None else None,
                    extensions=request.extensions)
        return args

    @staticmethod
    def _result(message):
        if not message.get('ok'):
            raise WorkerError(message)
        return TranscriptionInfo.from_mapping(message.get('info') or {})

    def force_cpu(self):
        self.settings.device = 'cpu'
        if self._settings_store is not None:
            self._settings_store.save(self.manifest.id, asdict(self.settings))

    def cancel(self):
        self._host.cancel()

    def close(self):
        self._host.close()
