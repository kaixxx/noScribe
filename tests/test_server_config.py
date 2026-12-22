from pathlib import Path

import pytest

from noScribe.server.config import ServerConfig, load_server_config


def test_server_config_loads_paths_from_yaml(tmp_path):
    config_path = tmp_path / "server.yml"
    config_path.write_text(
        "\n".join([
            "host: 127.0.0.1",
            "port: 9000",
            "whisper_models_dir: /opt/models",
            "runtime_dir: /run/noscribe",
            "require_tmpfs: true",
        ]),
        encoding="utf-8",
    )

    config = load_server_config(config_path)

    assert config.whisper_models_dir == Path("/opt/models")
    assert config.runtime_dir == Path("/run/noscribe")


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.2", "example.org"])
def test_server_config_refuses_non_loopback_binding(host):
    with pytest.raises(ValueError, match="loopback"):
        ServerConfig(host=host)


def test_server_config_refuses_string_booleans():
    with pytest.raises(ValueError, match="require_tmpfs must be a boolean"):
        ServerConfig(require_tmpfs="false")


def test_openai_transcription_defaults_can_be_configured_in_yaml(tmp_path):
    config_path = tmp_path / "server.yml"
    config_path.write_text(
        "openai_transcription:\n"
        "  model: local-crispasr/custom\n"
        "  language: de\n"
        "  include_disfluencies: true\n"
        "  response_format: srt\n"
        "  max_pending_requests: 1\n",
        encoding="utf-8",
    )
    settings = load_server_config(config_path).openai_transcription
    assert settings.model == "local-crispasr/custom"
    assert settings.language == "de"
    assert settings.include_disfluencies is True
    assert settings.response_format == "srt"
    assert settings.max_pending_requests == 1


@pytest.mark.parametrize("settings", [
    None, {"language": "invalid"}, {"include_disfluencies": "false"},
    {"response_format": "diarized_json"}, {"max_upload_bytes": 0},
    {"max_pending_requests": True}, {"unknown": True},
])
def test_openai_transcription_rejects_invalid_configuration(settings):
    with pytest.raises(ValueError):
        ServerConfig.from_mapping({"openai_transcription": settings})



@pytest.mark.parametrize("name", ["force_cpu", "cpu_threads", "vad_threshold"])
def test_server_config_rejects_central_worker_settings(name):
    with pytest.raises(ValueError, match="Unknown server configuration fields"):
        ServerConfig.from_mapping({name: 1})
