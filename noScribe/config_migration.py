"""One-time migration of released desktop settings into plugin-owned files."""
from dataclasses import asdict
import math
import os
from pathlib import Path

from .plugins.settings import DiarizationDeviceSettings, PluginSettingsStore, write_yaml

SETTINGS_SCHEMA_VERSION = 1
MOVED_KEYS = {
    'threads', 'voice_activity_detection_threshold', 'force_whisper_cpu',
    'force_pyannote_cpu', 'pyannote_force_cpu', 'force_nemotron_cpu',
}
OBSOLETE_KEYS = {'whisper_compute_type', 'whisper_beam_size', 'whisper_temperature'}


class ConfigMigrationError(RuntimeError):
    """Migration failed; startup must preserve the central configuration."""


def _cpu_device(value):
    value = str(value).strip().lower()
    if value in {'true', 'yes', 'on', '1'}:
        return 'cpu'
    if value in {'false', 'no', 'off', '0'}:
        return 'auto'
    raise ValueError('Invalid legacy CPU override; expected a boolean.')


def _threads(value):
    if isinstance(value, bool):
        raise ValueError('Invalid legacy threads setting.')
    number = float(value)
    if not math.isfinite(number) or not number.is_integer() or number < 1:
        raise ValueError('Invalid legacy threads setting.')
    return int(number)


def _threshold(value):
    if isinstance(value, bool):
        raise ValueError('Invalid legacy VAD threshold.')
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError('Invalid legacy VAD threshold.')
    return number


def _backup_original(path, raw):
    """Keep exact original bytes; reuse a matching backup when resuming."""
    base = path.with_name(path.name + '.pre-plugin-migration.bak')
    for suffix in range(10000):
        candidate = base if suffix == 0 else base.with_name(f'{base.name}.{suffix}')
        try:
            descriptor = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            if candidate.read_bytes() == raw:
                return candidate
            continue
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        return candidate
    raise OSError('Too many existing configuration migration backups.')


def migrate_desktop_settings(path: Path, config: dict, raw: bytes | None) -> dict:
    """Validate everything first, then write plugins and commit central config last."""
    version = config.get('settings_schema_version', 0)
    if type(version) is not int or version < 0:
        raise ConfigMigrationError('Invalid settings_schema_version in desktop configuration.')
    if version > SETTINGS_SCHEMA_VERSION:
        return config
    path = Path(path)
    result = {key: value for key, value in config.items()
              if key not in MOVED_KEYS | OBSOLETE_KEYS}
    if version == SETTINGS_SCHEMA_VERSION:
        # Older releases can reinsert central defaults. Never import them again.
        if result != config:
            try:
                write_yaml(path, result)
            except (OSError, ValueError, TypeError) as error:
                raise ConfigMigrationError(
                    f'Could not remove legacy settings from {path.name}: {error}. '
                    'The central configuration was not changed; check permissions and restart.'
                ) from error
        return result

    from .plugins.local_crispasr.settings import CrispASRWorkerSettings
    from .plugins.local_faster_whisper.settings import FasterWhisperWorkerSettings
    from .plugins.local_nemotron.settings import NemotronWorkerSettings

    store = PluginSettingsStore(path.parent / 'plugin-settings')
    updates = {}
    try:
        for plugin_id, schema in (
            ('local-crispasr', CrispASRWorkerSettings),
            ('local-faster-whisper', FasterWhisperWorkerSettings),
            # Pyannote itself is optional and omitted from desktop binaries.
            ('local-pyannote', DiarizationDeviceSettings),
            ('local-nemotron', NemotronWorkerSettings),
        ):
            values = store.load(plugin_id)
            if plugin_id in {'local-crispasr', 'local-faster-whisper'}:
                sources = (
                    ('cpu_threads', 'threads', _threads),
                    ('vad_threshold', 'voice_activity_detection_threshold', _threshold),
                    ('device', 'force_whisper_cpu', _cpu_device),
                )
            else:
                cpu_key = 'force_pyannote_cpu' if 'force_pyannote_cpu' in config else 'pyannote_force_cpu'
                if plugin_id == 'local-nemotron' and 'force_nemotron_cpu' in config:
                    cpu_key = 'force_nemotron_cpu'
                sources = (('device', cpu_key, _cpu_device),)
            for target, source, convert in sources:
                if target not in values and source in config:
                    values[target] = convert(config[source])
            updates[plugin_id] = asdict(schema.from_mapping(values))

        result['settings_schema_version'] = SETTINGS_SCHEMA_VERSION
        if raw is not None:
            _backup_original(path, raw)
        for plugin_id, values in updates.items():
            if values != store.load(plugin_id) or not store.path_for(plugin_id).exists():
                store.save(plugin_id, values)
        write_yaml(path, result)
        return result
    except (OSError, ValueError, TypeError) as error:
        raise ConfigMigrationError(
            f'Could not migrate {path.name}: {error}. The central configuration was not changed; '
            'correct the settings or permissions and restart to resume migration.'
        ) from error
