"""Local inference for installed CTranslate2 models."""
from ..local_asr import LocalASRPlugin
from .settings import FasterWhisperWorkerSettings


class LocalFasterWhisperPlugin(LocalASRPlugin):
    def __init__(self, host, model_paths, *, settings=None, settings_store=None):
        super().__init__(host, model_paths, settings=settings or FasterWhisperWorkerSettings(),
                         settings_store=settings_store)

    def list_models(self):
        return [self._descriptor(name, 'faster-whisper', self.manifest.capabilities)
                for name in self._model_paths]

    def transcribe(self, request, *, device_override=None, **callbacks):
        from .worker import whisper_proc_entrypoint

        args = self._worker_args(request, device_override)
        return self._result(self._host.run_transcription_worker(whisper_proc_entrypoint, args, **callbacks))
