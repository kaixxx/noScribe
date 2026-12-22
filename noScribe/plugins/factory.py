"""Construction of the backend plugins shipped with noScribe."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping
from pathlib import Path

from ..inference import InferenceWorkerError, LocalInferenceBackend, LocalWorkerSettings
from .local_faster_whisper import LocalFasterWhisperPlugin
from .local_faster_whisper.settings import FasterWhisperWorkerSettings
from .local_nemotron import LocalNemotronPlugin
from .local_nemotron.settings import NemotronWorkerSettings
from .local_crispasr import LocalCrispASRPlugin
from .local_crispasr.settings import CrispASRWorkerSettings
from .settings import PluginSettingsStore
from .remote_http import NOSCRIBE_HTTP_DRIVER, RemoteHttpPlugin
from .remote_profiles import RemoteBackendProfile
from .registry import BackendRegistry


@dataclass(frozen=True)
class RemoteBackendRegistrationError:
    profile: RemoteBackendProfile
    message: str
    user_message_id: str | None = None

    @classmethod
    def from_exception(cls, profile: RemoteBackendProfile, error: Exception):
        message_id = error.user_message_id if isinstance(error, InferenceWorkerError) else None
        return cls(profile, str(error), message_id)


def create_builtin_registry(
    model_paths: Mapping[str, str],
    settings: LocalWorkerSettings | None = None,
    settings_dir: Path | None = None,
    *,
    nemotron_defaults: NemotronWorkerSettings | None = None,
) -> BackendRegistry:
    """Create the registry without treating built-ins as special at runtime."""
    store = PluginSettingsStore(settings_dir) if settings_dir is not None else None
    faster_settings = FasterWhisperWorkerSettings.from_mapping(
        store.load("local-faster-whisper") if store else {},
        defaults=FasterWhisperWorkerSettings(
            device="cpu" if settings.force_whisper_cpu else "auto",
            cpu_threads=settings.cpu_threads, vad_threshold=settings.vad_threshold,
        ) if settings is not None else None,
    )
    crispasr_settings = CrispASRWorkerSettings.from_mapping(
        store.load("local-crispasr") if store else {},
        defaults=CrispASRWorkerSettings(
            device="cpu" if settings.force_whisper_cpu else "auto",
            cpu_threads=settings.cpu_threads,
            vad_threshold=settings.vad_threshold,
        ) if settings is not None else None,
    )
    if settings is not None:
        settings.cpu_threads = crispasr_settings.cpu_threads
        settings.vad_threshold = crispasr_settings.vad_threshold
    host = LocalInferenceBackend(settings=settings)
    crispasr_models = {name: path for name, path in model_paths.items() if not Path(path).is_dir()}
    faster_models = {name: path for name, path in model_paths.items() if Path(path).is_dir()}
    nemotron_settings = NemotronWorkerSettings.from_mapping(
        store.load("local-nemotron") if store else {}, defaults=nemotron_defaults,
    )
    return BackendRegistry([
        LocalCrispASRPlugin(host, crispasr_models, settings=crispasr_settings, settings_store=store),
        LocalFasterWhisperPlugin(host, faster_models, settings=faster_settings, settings_store=store),
        LocalNemotronPlugin(host, settings=nemotron_settings, settings_store=store),
    ])


def register_remote_profiles(
    registry: BackendRegistry,
    profiles: tuple[RemoteBackendProfile, ...],
) -> tuple[RemoteBackendRegistrationError, ...]:
    """Connect enabled profiles without letting one failure block the rest."""
    errors = []
    for profile in profiles:
        if not profile.enabled:
            continue
        try:
            if profile.driver != NOSCRIBE_HTTP_DRIVER:
                raise ValueError(
                    f"Unsupported remote backend driver: {profile.driver!r}"
                )
            registry.register(RemoteHttpPlugin(profile))
        except Exception as error:
            errors.append(RemoteBackendRegistrationError.from_exception(profile, error))
    return tuple(errors)


def refresh_remote_profiles(
    registry: BackendRegistry,
    profiles: tuple[RemoteBackendProfile, ...],
) -> tuple[RemoteBackendRegistrationError, ...]:
    """Refresh connected remotes and retry profiles unavailable at startup."""
    errors = []
    for profile in profiles:
        if not profile.enabled:
            continue
        try:
            try:
                plugin = registry.get(profile.id)
            except ValueError:
                plugin = RemoteHttpPlugin(profile)
                registry.register(plugin)
                continue
            if not isinstance(plugin, RemoteHttpPlugin):
                raise ValueError(
                    f"Backend ID {profile.id!r} is already used by another plugin."
                )
            plugin.refresh_models()
        except Exception as error:
            errors.append(RemoteBackendRegistrationError.from_exception(profile, error))
    return tuple(errors)


def sync_remote_profiles(
    registry: BackendRegistry,
    profiles: tuple[RemoteBackendProfile, ...],
) -> tuple[RemoteBackendRegistrationError, ...]:
    """Make registered remote plugins match the persisted profile set."""
    desired = {profile.id: profile for profile in profiles if profile.enabled}

    for manifest in registry.list_plugins():
        try:
            plugin = registry.get(manifest.id)
        except ValueError:
            continue
        if not isinstance(plugin, RemoteHttpPlugin):
            continue
        profile = desired.get(manifest.id)
        if profile is None or plugin.profile != profile:
            registry.unregister(manifest.id)

    return refresh_remote_profiles(registry, tuple(desired.values()))
