"""CrispASR capabilities and native-session recovery policy."""
from ...inference import InferenceCancelled
from ...asr_assets import MODEL_LABELS
from .models import engine
from ..local_asr import LocalASRPlugin
from .settings import CrispASRWorkerSettings


class LocalCrispASRPlugin(LocalASRPlugin):
    def __init__(self, host, model_paths, *, settings=None, settings_store=None):
        super().__init__(host, model_paths, settings=settings or CrispASRWorkerSettings(),
                         settings_store=settings_store)

    def list_models(self):
        models = []
        for name, path in self._model_paths.items():
            backend = engine(path) or 'crispasr'
            capabilities = self.manifest.capabilities
            if backend == 'cohere_v2':
                capabilities = capabilities - {'multilingual'}
            elif backend not in {'crispasr', 'whisper'}:
                import crispasr
                caps = crispasr.backend_capabilities(backend)
                capabilities = {'transcription'}
                if 'word-timestamps' in caps:
                    capabilities.add('word_timestamps')
                if 'language-detect' in caps:
                    capabilities.add('language_detection')
            models.append(self._descriptor(name, backend, capabilities,
                                           display_name=MODEL_LABELS.get(name, name)))
        return models

    def transcribe(self, request, *, device_override=None, **callbacks):
        from .worker import whisper_proc_entrypoint

        args = self._worker_args(request, device_override)
        last_retry_sample = -1
        while True:
            if self._host.cancelled or callbacks.get('is_cancelled', lambda: False)():
                raise InferenceCancelled('Inference canceled')
            result = self._host.run_transcription_worker(whisper_proc_entrypoint, args, **callbacks)
            if result.get('ok'):
                return self._result(result)
            retry = result.get('retry_window')
            if (retry is None or result.get('device') != 'cuda'
                    or retry['sample'] <= last_retry_sample
                    or retry['sample'] < args.get('resume_sample', 0)):
                return self._result(result)
            last_retry_sample = retry['sample']
            callbacks.get('on_log', lambda *args: None)(
                'warn', f'CrispASR CUDA access violation at {last_retry_sample / 16000:.2f} s. '
                'Resuming in a fresh process.')
            args.update(device='cuda', resume_sample=last_retry_sample,
                        resume_previous=retry['previous'])
