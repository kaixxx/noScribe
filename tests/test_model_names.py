"""Display names may change without changing model files or server references."""
import pytest
import yaml

from noScribe.asr_assets import MODEL_LABELS, WHISPER_MODEL_ID
from noScribe.config import load_config, migrate_model_selection
from noScribe.plugins.factory import create_builtin_registry
from noScribe.server.processor import RegistryWorkflowProcessor


@pytest.mark.parametrize('key', ['last_whisper_model', 'last_transcription_model'])
@pytest.mark.parametrize('old,model_id', [
    ('precise', 'precise'), ('fast', 'fast'),
    ('Whisper - more languages', WHISPER_MODEL_ID),
    ('whisper- more languages', WHISPER_MODEL_ID),
    ('precise (Cohere 2b)', 'precise'), ('fast (Cohere nano)', 'fast'),
    ('more languages (Whisper)', WHISPER_MODEL_ID),
    ('local-whisper:fast', 'fast'),
    ('local-crispasr:precise', 'precise'),
    ('local-crispasr:Whisper - more languages', WHISPER_MODEL_ID),
])
def test_saved_selection_migrates_to_stable_model_reference(tmp_path, key, old, model_id):
    path = tmp_path / 'config.yml'
    original = {key: old, 'locale': 'de', 'number_threads': 8}
    path.write_text(yaml.safe_dump(original), encoding='utf-8')
    config = load_config(path).config
    assert config == {'last_transcription_model': f'local-crispasr:{model_id}',
                      'locale': 'de', 'number_threads': 8}
    migrate_model_selection(config)
    assert config['last_transcription_model'] == f'local-crispasr:{model_id}'
    assert yaml.safe_load(path.read_text(encoding='utf-8')) == original


@pytest.mark.parametrize('key', ['last_whisper_model', 'last_transcription_model'])
@pytest.mark.parametrize('value', ['my special model', 'local-faster-whisper:precise',
                                  'server:local-crispasr/fast', None])
def test_custom_and_remote_selections_remain_unchanged(key, value):
    config = {key: value}
    migrate_model_selection(config)
    assert config == {'last_transcription_model': value}


def test_current_selection_takes_precedence_over_obsolete_config_key():
    config = {'last_whisper_model': 'fast', 'last_transcription_model': 'server:custom'}
    migrate_model_selection(config)
    assert config == {'last_transcription_model': 'server:custom'}


def test_catalogue_and_server_offer_new_names_with_unchanged_ids(monkeypatch):
    monkeypatch.setattr('noScribe.plugins.local_crispasr.plugin.engine', lambda path: 'whisper')
    registry = create_builtin_registry({model: f'{model}.bin' for model in MODEL_LABELS})
    models = registry.list_models('transcription')
    assert {model.ref.model_id: model.display_name for model in models} == MODEL_LABELS
    assert set(registry.model_options('transcription')) == set(MODEL_LABELS.values())
    processor = RegistryWorkflowProcessor(registry)
    advertised = {model['id']: model['name'] for model in processor.list_models()
                  if 'transcription' in model['capabilities']}
    assert advertised == {f'local-crispasr/{model}': label for model, label in MODEL_LABELS.items()}
