"""Released desktop settings survive interrupted migration into plugin files."""
from codecs import BOM_UTF8

import pytest
import yaml

from noScribe.config import load_config
from noScribe.config_migration import ConfigMigrationError, MOVED_KEYS, OBSOLETE_KEYS
from noScribe.plugins.settings import PluginSettingsStore


def source(tmp_path, values):
    path = tmp_path / 'config.yml'
    path.write_text(yaml.safe_dump(values, allow_unicode=True), encoding='utf-8')
    return path, PluginSettingsStore(tmp_path / 'plugin-settings')


def test_released_config_is_backed_up_and_migrated_without_losing_general_options(tmp_path):
    path = tmp_path / 'config.yml'
    raw = BOM_UTF8 + (
        '# Original hand-edited settings\napp_version: "0.8"\nlocale: de\n'
        'threads: "6"\nvoice_activity_detection_threshold: "0.35"\n'
        'force_whisper_cpu: "true"\nforce_pyannote_cpu: true\n'
        'whisper_compute_type: float16\nwhisper_beam_size: 3\nwhisper_temperature: 0.2\n'
        'last_whisper_model: fast\nlast_language: Français\ntimestamp_interval: 90000\n'
        'custom_settings: {enabled: true}\n'
    ).encode('utf-8')
    path.write_bytes(raw)
    result = load_config(path, migrate_plugins=True)
    assert result.error is None
    assert result.config['settings_schema_version'] == 1
    assert result.config['last_transcription_model'] == 'local-crispasr:fast'
    assert not (MOVED_KEYS | OBSOLETE_KEYS) & result.config.keys()
    assert result.config['last_language'] == 'Français'
    assert result.config['timestamp_interval'] == 90000
    assert result.config['custom_settings'] == {'enabled': True}
    assert (tmp_path / 'config.yml.pre-plugin-migration.bak').read_bytes() == raw
    assert yaml.safe_load(path.read_text(encoding='utf-8')) == result.config
    store = PluginSettingsStore(tmp_path / 'plugin-settings')
    assert store.load('local-crispasr') == {
        'device': 'cpu', 'cpu_threads': 6, 'vad_threshold': 0.35, 'mark_chunk_boundaries': False}
    assert store.load('local-faster-whisper') == {
        'device': 'cpu', 'cpu_threads': 6, 'vad_threshold': 0.35}
    assert store.load('local-pyannote') == store.load('local-nemotron') == {'device': 'cpu'}


@pytest.mark.parametrize('key', ['force_pyannote_cpu', 'pyannote_force_cpu'])
@pytest.mark.parametrize('value,device', [(True, 'cpu'), ('True', 'cpu'), (1, 'cpu'),
                                         (False, 'auto'), ('off', 'auto'), (0, 'auto')])
def test_old_diarization_cpu_flag_also_applies_to_nemotron(tmp_path, key, value, device):
    path, store = source(tmp_path, {key: value})
    config = load_config(path, migrate_plugins=True).config
    assert key not in config
    assert store.load('local-pyannote')['device'] == device
    assert store.load('local-nemotron')['device'] == device


def test_existing_plugin_fields_take_precedence_and_missing_fields_are_filled(tmp_path):
    path, store = source(tmp_path, {'threads': 8, 'force_whisper_cpu': True,
                                   'voice_activity_detection_threshold': 0.25,
                                   'force_pyannote_cpu': True})
    store.save('local-crispasr', {'device': 'cuda', 'cpu_threads': 2, 'mark_chunk_boundaries': True})
    store.save('local-nemotron', {'device': 'auto'})
    load_config(path, migrate_plugins=True)
    assert store.load('local-crispasr') == {
        'device': 'cuda', 'cpu_threads': 2, 'vad_threshold': 0.25, 'mark_chunk_boundaries': True}
    assert store.load('local-faster-whisper')['cpu_threads'] == 8
    assert store.load('local-faster-whisper')['device'] == 'cpu'
    assert store.load('local-nemotron')['device'] == 'auto'
    assert store.load('local-pyannote')['device'] == 'cpu'


def test_explicit_central_nemotron_preference_overrides_inherited_pyannote_preference(tmp_path):
    path, store = source(tmp_path, {'force_pyannote_cpu': True, 'force_nemotron_cpu': False})
    load_config(path, migrate_plugins=True)
    assert store.load('local-nemotron')['device'] == 'auto'
    assert store.load('local-pyannote')['device'] == 'cpu'


def test_migration_only_runs_once_and_keeps_later_plugin_edits(tmp_path):
    path, store = source(tmp_path, {'threads': 8})
    load_config(path, migrate_plugins=True)
    store.save('local-crispasr', {'cpu_threads': 12})
    files = [path, *store.directory.iterdir(), *tmp_path.glob('*.bak')]
    before = {item: (item.read_bytes(), item.stat().st_mtime_ns) for item in files}
    load_config(path, migrate_plugins=True)
    assert {item: (item.read_bytes(), item.stat().st_mtime_ns) for item in files} == before
    assert store.load('local-crispasr') == {'cpu_threads': 12}


def test_reinserted_legacy_values_are_removed_without_importing_them_again(tmp_path, monkeypatch):
    path, store = source(tmp_path, {'threads': 8, 'force_whisper_cpu': True})
    load_config(path, migrate_plugins=True)
    store.save('local-crispasr', {'cpu_threads': 12, 'device': 'cuda'})
    files = [*store.directory.iterdir(), *tmp_path.glob('*.bak*')]
    before = {item: (item.read_bytes(), item.stat().st_mtime_ns) for item in files}
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    # Simulate defaults written by an older release, including unusable old values.
    config.update({key: 'old default' for key in MOVED_KEYS | OBSOLETE_KEYS})
    config['last_language'] = 'French'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')

    def unexpected(*args):
        pytest.fail('A completed migration must not read or write plugin files')

    monkeypatch.setattr(PluginSettingsStore, 'load', unexpected)
    monkeypatch.setattr(PluginSettingsStore, 'save', unexpected)
    cleaned = load_config(path, migrate_plugins=True).config
    assert not (MOVED_KEYS | OBSOLETE_KEYS) & cleaned.keys()
    assert cleaned['last_language'] == 'French'
    assert cleaned['settings_schema_version'] == 1
    assert yaml.safe_load(path.read_text(encoding='utf-8')) == cleaned
    assert {item: (item.read_bytes(), item.stat().st_mtime_ns) for item in files} == before
    assert len(list(tmp_path.glob('*.bak*'))) == 1


def test_cleanup_does_not_restore_missing_plugin_files_from_old_defaults(tmp_path):
    path, store = source(tmp_path, {'threads': 8})
    config = load_config(path, migrate_plugins=True).config
    store.path_for('local-crispasr').unlink()
    config['threads'] = 99
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    assert 'threads' not in load_config(path, migrate_plugins=True).config
    assert not store.path_for('local-crispasr').exists()


def test_cleanup_write_failure_preserves_config_and_plugin_files(tmp_path, monkeypatch):
    path, store = source(tmp_path, {'settings_schema_version': 1, 'threads': 99})
    store.save('local-crispasr', {'cpu_threads': 12})
    original = path.read_bytes()
    plugin = store.path_for('local-crispasr').read_bytes()

    def fail(*args):
        raise PermissionError('simulated cleanup write failure')

    monkeypatch.setattr('noScribe.config_migration.write_yaml', fail)
    with pytest.raises(ConfigMigrationError, match='central configuration was not changed'):
        load_config(path, migrate_plugins=True)
    assert path.read_bytes() == original
    assert store.path_for('local-crispasr').read_bytes() == plugin


def test_future_schema_version_is_not_downgraded_or_cleaned(tmp_path):
    path, store = source(tmp_path, {'settings_schema_version': 2, 'threads': 99})
    original = path.read_bytes()
    assert load_config(path, migrate_plugins=True).config['threads'] == 99
    assert path.read_bytes() == original
    assert not store.directory.exists()


def test_migration_resumes_after_partial_plugin_write_failure(tmp_path, monkeypatch):
    path, store = source(tmp_path, {'threads': 7, 'force_pyannote_cpu': True})
    original = path.read_bytes()
    save = PluginSettingsStore.save
    calls = []

    def fail_second(self, plugin_id, values):
        assert path.read_bytes() == original  # No schema marker before all files succeed.
        calls.append(plugin_id)
        if len(calls) == 2:
            raise PermissionError('simulated blocked plugin file')
        save(self, plugin_id, values)

    with monkeypatch.context() as context:
        context.setattr(PluginSettingsStore, 'save', fail_second)
        with pytest.raises(ConfigMigrationError, match='central configuration was not changed'):
            load_config(path, migrate_plugins=True)
    assert path.read_bytes() == original
    assert store.load('local-crispasr')['cpu_threads'] == 7
    first_stat = store.path_for('local-crispasr').stat().st_mtime_ns
    config = load_config(path, migrate_plugins=True).config
    assert config['settings_schema_version'] == 1
    assert store.load('local-faster-whisper')['cpu_threads'] == 7
    assert store.load('local-nemotron')['device'] == 'cpu'
    assert store.path_for('local-crispasr').stat().st_mtime_ns == first_stat
    assert len(list(tmp_path.glob('*.bak*'))) == 1
    assert (tmp_path / 'config.yml.pre-plugin-migration.bak').read_bytes() == original


def test_failed_central_commit_can_be_retried(tmp_path, monkeypatch):
    path, store = source(tmp_path, {'threads': 3})
    original = path.read_bytes()
    with monkeypatch.context() as context:
        def fail(*args):
            raise OSError('simulated central write failure')
        context.setattr('noScribe.config_migration.write_yaml', fail)
        with pytest.raises(ConfigMigrationError):
            load_config(path, migrate_plugins=True)
    assert path.read_bytes() == original
    assert store.load('local-crispasr')['cpu_threads'] == 3
    assert load_config(path, migrate_plugins=True).config['settings_schema_version'] == 1
    assert len(list(tmp_path.glob('*.bak*'))) == 1


@pytest.mark.parametrize('options', [
    {'threads': 0}, {'threads': True}, {'threads': 'bad'},
    {'voice_activity_detection_threshold': 'nan'}, {'voice_activity_detection_threshold': 2},
    {'force_whisper_cpu': 'maybe'},
])
def test_invalid_legacy_values_do_not_change_any_file(tmp_path, options):
    path, store = source(tmp_path, options)
    original = path.read_bytes()
    with pytest.raises(ConfigMigrationError):
        load_config(path, migrate_plugins=True)
    assert path.read_bytes() == original
    assert not store.directory.exists()
    assert not list(tmp_path.glob('*.bak*'))


def test_invalid_plugin_file_is_not_overwritten(tmp_path):
    path, store = source(tmp_path, {'threads': 8})
    store.save('local-faster-whisper', {'device': 'metal'})
    original, plugin = path.read_bytes(), store.path_for('local-faster-whisper').read_bytes()
    with pytest.raises(ConfigMigrationError):
        load_config(path, migrate_plugins=True)
    assert path.read_bytes() == original
    assert store.path_for('local-faster-whisper').read_bytes() == plugin
    assert not store.path_for('local-crispasr').exists()


def test_backup_failure_prevents_all_writes(tmp_path, monkeypatch):
    path, store = source(tmp_path, {'threads': 8})
    original = path.read_bytes()
    def fail(*args):
        raise PermissionError('backup denied')
    monkeypatch.setattr('noScribe.config_migration._backup_original', fail)
    with pytest.raises(ConfigMigrationError):
        load_config(path, migrate_plugins=True)
    assert path.read_bytes() == original
    assert not store.directory.exists()


def test_existing_different_backup_is_preserved(tmp_path):
    path, store = source(tmp_path, {'threads': 8})
    backup = tmp_path / 'config.yml.pre-plugin-migration.bak'
    backup.write_bytes(b'older original settings')
    original = path.read_bytes()
    load_config(path, migrate_plugins=True)
    assert backup.read_bytes() == b'older original settings'
    assert (tmp_path / 'config.yml.pre-plugin-migration.bak.1').read_bytes() == original


def test_fresh_installation_gets_plugin_defaults_without_a_backup(tmp_path):
    path = tmp_path / 'config.yml'
    config = load_config(path, migrate_plugins=True).config
    store = PluginSettingsStore(tmp_path / 'plugin-settings')
    assert config == {'settings_schema_version': 1}
    assert store.load('local-crispasr')['cpu_threads'] == 4
    assert store.load('local-faster-whisper')['device'] == 'auto'
    assert store.load('local-nemotron')['device'] == 'auto'
    assert not list(tmp_path.glob('*.bak*'))


def test_migration_works_when_optional_pyannote_package_is_not_shipped(tmp_path, monkeypatch):
    import builtins
    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        if 'local_pyannote' in name:
            raise ModuleNotFoundError('Pyannote is excluded from desktop binaries')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', checked_import)
    path, store = source(tmp_path, {'force_pyannote_cpu': True})
    assert load_config(path, migrate_plugins=True).config['settings_schema_version'] == 1
    assert store.load('local-pyannote') == store.load('local-nemotron') == {'device': 'cpu'}
