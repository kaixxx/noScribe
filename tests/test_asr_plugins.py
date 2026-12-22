"""The two local ASR engines own their policy and share only process plumbing."""
from types import SimpleNamespace

import pytest

from noScribe.inference import LocalWorkerSettings, TranscriptionRequest
from noScribe.models import ModelRef
from noScribe.plugins.factory import create_builtin_registry
from noScribe.plugins.local_crispasr import LocalCrispASRPlugin
from noScribe.plugins.local_crispasr.settings import CrispASRWorkerSettings
from noScribe.plugins.local_faster_whisper import LocalFasterWhisperPlugin
from noScribe.plugins.local_faster_whisper.settings import FasterWhisperWorkerSettings
from noScribe.plugins.settings import PluginSettingsStore


def test_catalogue_assigns_models_and_settings_to_distinct_plugins(tmp_path, monkeypatch):
    folder = tmp_path / 'custom'
    folder.mkdir()
    weight = tmp_path / 'cohere.gguf'
    monkeypatch.setattr('noScribe.plugins.local_crispasr.plugin.engine', lambda path: 'cohere_v2')
    store = PluginSettingsStore(tmp_path / 'settings')
    store.save('local-crispasr', {'device': 'cpu', 'cpu_threads': 8, 'mark_chunk_boundaries': True})
    store.save('local-faster-whisper', {'device': 'cuda', 'cpu_threads': 2})
    registry = create_builtin_registry({'precise': str(weight), 'custom': str(folder)},
                                       settings_dir=tmp_path / 'settings')
    models = {str(model.ref): model for model in registry.list_models('transcription')}
    assert set(models) == {'local-crispasr:precise', 'local-faster-whisper:custom'}
    assert models['local-crispasr:precise'].engine == 'cohere_v2'
    assert models['local-faster-whisper:custom'].engine == 'faster-whisper'
    crisp = registry.get('local-crispasr')
    faster = registry.get('local-faster-whisper')
    assert crisp.settings.cpu_threads == 8
    assert faster.settings.cpu_threads == 2
    assert crisp.settings is not faster.settings
    assert crisp._host is faster._host  # Shared process lifecycle, no shared model policy.
    crisp.force_cpu()
    assert store.load('local-faster-whisper')['device'] == 'cuda'
    with pytest.raises(ValueError, match='Unknown inference backend'):
        registry.get('local-whisper')


def test_old_plugin_settings_are_ignored_and_new_defaults_are_independent(tmp_path):
    (tmp_path / 'local-whisper.yml').write_text('device: invalid\n', encoding='utf-8')
    registry = create_builtin_registry({}, settings_dir=tmp_path)
    assert registry.get('local-crispasr').settings == CrispASRWorkerSettings()
    assert registry.get('local-faster-whisper').settings == FasterWhisperWorkerSettings()
    store = PluginSettingsStore(tmp_path)
    store.save('local-crispasr', {'cpu_threads': 12})
    registry = create_builtin_registry({}, LocalWorkerSettings(), tmp_path)
    assert registry.get('local-crispasr').settings.cpu_threads == 12
    assert registry.get('local-faster-whisper').settings.cpu_threads == 4


@pytest.mark.parametrize('plugin_type,backend', [
    (LocalCrispASRPlugin, 'local-crispasr'),
    (LocalFasterWhisperPlugin, 'local-faster-whisper'),
])
def test_plugins_dispatch_to_their_own_worker(plugin_type, backend):
    calls = []

    def run(entrypoint, args, **callbacks):
        calls.append((entrypoint.__module__, args))
        return {'ok': True, 'info': {'duration': 3.0}}

    host = SimpleNamespace(reset_cancel=lambda: None, cancelled=False, run_transcription_worker=run)
    plugin = plugin_type(host, {'custom': 'model-path'})
    request = TranscriptionRequest('audio.wav', ModelRef(backend, 'custom'), language='de')
    assert plugin.transcribe(request, device_override='cpu', on_segment=lambda segment: None).duration == 3
    module, args = calls[0]
    assert module == plugin_type.__module__.rpartition('.')[0] + '.worker'
    assert args['device'] == 'cpu' and args['language'] == 'de'
    assert plugin.settings.device == 'auto'
    assert ('mark_chunk_boundaries' in args) is (backend == 'local-crispasr')
    with pytest.raises(ValueError, match='Wrong backend'):
        plugin.transcribe(TranscriptionRequest('audio.wav', ModelRef('other', 'custom')))


@pytest.mark.parametrize('options', [
    {'device': 'metal'}, {'device': 'vulkan'}, {'mark_chunk_boundaries': True},
    {'cpu_threads': 0}, {'cpu_threads': True}, {'vad_threshold': float('nan')},
])
def test_faster_whisper_rejects_settings_from_other_backends(options):
    with pytest.raises(ValueError):
        FasterWhisperWorkerSettings.from_mapping(options)


def test_bare_model_names_select_the_discovered_backend():
    from noScribe.main import _model_ref
    from noScribe.models import ModelDescriptor

    ref = ModelRef('local-faster-whisper', 'Interview DE')
    catalogue = {str(ref): ModelDescriptor(ref, 'Interview DE', 'faster-whisper')}
    assert _model_ref('Interview DE', catalogue) == ref
    assert _model_ref('precise', catalogue) == ModelRef('local-crispasr', 'precise')


@pytest.mark.parametrize('backend', ['local-crispasr', 'local-faster-whisper'])
def test_server_cpu_retry_supports_both_local_asr_plugins(backend):
    from noScribe.server.processor import RegistryWorkflowProcessor
    from noScribe.worker_errors import WorkerError, error_result

    registry = SimpleNamespace(list_models=lambda: [],
                               get=lambda name: SimpleNamespace(settings=SimpleNamespace(device='auto')))
    processor = RegistryWorkflowProcessor(registry)
    attempts, retries = [], []

    def operation(request, device_override=None, **callbacks):
        attempts.append(device_override)
        if device_override is None:
            raise WorkerError(error_result(RuntimeError('CUDA out of memory'), 'cuda', 'transcription'))
        return 'CPU result'

    request = TranscriptionRequest('audio.wav', ModelRef(backend, 'custom'))
    assert processor._run_with_cpu_retry(operation, request, on_retry=lambda: retries.append(True),
                                         is_cancelled=lambda: False) == 'CPU result'
    assert attempts == [None, 'cpu'] and retries == [True]


def test_faster_whisper_discovery_does_not_require_crispasr(tmp_path, monkeypatch):
    import builtins
    import struct
    from noScribe.transcription import engine

    (tmp_path / 'model.bin').write_bytes(struct.pack('<IH', 6, 12) + b'WhisperSpec\0')
    for filename in ('config.json', 'tokenizer.json', 'vocabulary.json'):
        (tmp_path / filename).write_text('{}', encoding='utf-8')
    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        assert name != 'crispasr'
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', checked_import)
    assert engine(tmp_path) == 'faster-whisper'
