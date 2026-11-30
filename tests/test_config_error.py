"""Regression tests for unreadable or non-mapping config.yml files (#358)."""

import locale
import os
import subprocess
import sys
import textwrap
from codecs import BOM_UTF8
from pathlib import Path

import pytest

from noScribe.config import load_config


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252"])
def test_load_config_valid_mapping(tmp_path, monkeypatch, encoding):
    monkeypatch.setattr(locale, "getencoding", lambda: "cp1252")
    cfg = tmp_path / "config.yml"
    cfg.write_text("locale: de\nlast_language: Español\n", encoding=encoding)

    result = load_config(cfg)

    assert result.config == {"locale": "de", "last_language": "Español"}
    assert result.error is None
    assert result.backup_path is None
    assert cfg.exists()


def test_load_config_invalid_utf8_with_bom_backs_up_original(tmp_path, monkeypatch):
    monkeypatch.setattr(locale, "getencoding", lambda: "cp1252")
    cfg = tmp_path / "config.yml"
    raw = BOM_UTF8 + "last_language: Español\n".encode("cp1252")
    cfg.write_bytes(raw)

    result = load_config(cfg)

    assert result.config == {}
    assert result.error is not None
    assert result.backup_path == tmp_path / "config.yml.broken"
    assert result.backup_path.read_bytes() == raw


def test_load_config_missing_and_empty(tmp_path):
    missing = tmp_path / "missing.yml"
    res_missing = load_config(missing)
    assert res_missing.config == {}
    assert res_missing.error is None
    assert res_missing.backup_path is None

    empty = tmp_path / "empty.yml"
    empty.write_text("# comment only\n", encoding="utf-8")
    res_empty = load_config(empty)
    assert res_empty.config == {}
    assert res_empty.error is None
    assert res_empty.backup_path is None
    assert not (tmp_path / "empty.yml.broken").exists()


def test_load_config_yaml_syntax_error_backs_up_and_reports_location(tmp_path):
    cfg = tmp_path / "config.yml"
    broken_content = (
        "locale: de\n"
        "threads: 6\n"
        "last_language: German\n"
        "whisper_xpu: 'cpu'\n"
        "auto_save: 'False\n"
    )
    cfg.write_text(broken_content, encoding="utf-8")

    result = load_config(cfg)

    backup = tmp_path / "config.yml.broken"
    assert result.config == {}
    assert result.backup_path == backup
    assert not cfg.exists()
    assert backup.read_text(encoding="utf-8") == broken_content
    assert result.error is not None
    assert "config.yml.broken" in result.error
    assert "line 5" in result.error
    assert "column 12" in result.error


@pytest.mark.parametrize("raw_text", [
    "auto_save False\n",
    "- item1\n- item2\n",
    "42\n",
])
def test_load_config_non_mapping_backs_up_and_returns_defaults(tmp_path, raw_text):
    cfg = tmp_path / "config.yml"
    cfg.write_text(raw_text, encoding="utf-8")

    result = load_config(cfg)

    backup = tmp_path / "config.yml.broken"
    assert result.config == {}
    assert result.backup_path == backup
    assert not cfg.exists()
    assert backup.read_text(encoding="utf-8") == raw_text
    assert result.error is not None
    assert "config.yml.broken" in result.error
    assert "mapping" in result.error


def test_load_config_does_not_overwrite_existing_backup(tmp_path):
    cfg = tmp_path / "config.yml"
    first_backup = tmp_path / "config.yml.broken"
    first_backup.write_text("older broken config\n", encoding="utf-8")
    cfg.write_text("auto_save: 'False\n", encoding="utf-8")

    result = load_config(cfg)

    second_backup = tmp_path / "config.yml.broken.1"
    assert result.backup_path == second_backup
    assert first_backup.read_text(encoding="utf-8") == "older broken config\n"
    assert second_backup.read_text(encoding="utf-8") == "auto_save: 'False\n"


REPO = Path(__file__).resolve().parent.parent


def test_load_config_backup_failure_leaves_file_untouched(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yml"
    broken_content = "auto_save: 'False\n"
    cfg.write_text(broken_content, encoding="utf-8")

    def _fail_replace(src, dst):
        raise PermissionError("backup blocked")

    monkeypatch.setattr(os, "replace", _fail_replace)

    result = load_config(cfg)

    assert result.config == {}
    assert result.backup_path is None
    assert cfg.read_text(encoding="utf-8") == broken_content
    assert result.error is not None
    assert "could not back it up" in result.error


def test_load_config_backup_path_permission_error_leaves_file_untouched(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yml"
    broken_content = "auto_save: 'False\n"
    cfg.write_text(broken_content, encoding="utf-8")
    backup = tmp_path / "config.yml.broken"
    exists = Path.exists

    def _deny_backup_check(path, *args, **kwargs):
        if path == backup:
            raise PermissionError("backup path inaccessible")
        return exists(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "exists", _deny_backup_check)
        result = load_config(cfg)

    assert result.config == {}
    assert result.backup_path is None
    assert cfg.read_text(encoding="utf-8") == broken_content
    assert not backup.exists()
    assert result.error is not None
    assert "could not back it up" in result.error


def _run_main_import(
    tmp_path: Path, config_text: str, *, fail_backup: bool = False
) -> subprocess.CompletedProcess:
    cfg = tmp_path / "config.yml"
    cfg.write_text(config_text, encoding="utf-8")
    backup_hook = (
        "import os\n"
        "def _deny_replace(src, dst):\n"
        "    raise PermissionError('backup blocked')\n"
        "os.replace = _deny_replace\n"
        if fail_backup
        else ""
    )
    expected_fragment = (
        "could not back it up" if fail_backup else "config.yml.broken"
    )
    child = textwrap.dedent(f"""
        import sys
        import types

        def _stub_if_missing(name, attrs, check_attr=None):
            try:
                mod = __import__(name, fromlist=[check_attr] if check_attr else [])
                if check_attr and not hasattr(mod, check_attr):
                    raise ImportError(check_attr)
            except Exception:
                mod = types.ModuleType(name)
                for k, v in attrs.items():
                    setattr(mod, k, v)
                sys.modules[name] = mod

        class _CTkBase:
            def __init__(self, *a, **kw): pass

        class _CTkScalingBase:
            pass

        _stub_if_missing("AdvancedHTMLParser", {{}})
        _stub_if_missing("customtkinter", {{
            "set_appearance_mode": lambda *a, **kw: None,
            "set_default_color_theme": lambda *a, **kw: None,
            "CTk": _CTkBase,
            "CTkFrame": _CTkBase,
            "CTkEntry": _CTkBase,
            "ThemeManager": object,
        }}, check_attr="ThemeManager")
        _stub_if_missing("customtkinter.windows", {{}})
        _stub_if_missing("customtkinter.windows.widgets", {{}})
        _stub_if_missing("customtkinter.windows.widgets.scaling", {{
            "CTkScalingBaseClass": _CTkScalingBase,
        }}, check_attr="CTkScalingBaseClass")
        _stub_if_missing("i18n", {{"t": lambda k, **kw: k}})
        _stub_if_missing("cpufeature", {{"CPUFeature": {{"num_physical_cores": 4}}}})
        _stub_if_missing("faster_whisper", {{}})
        _stub_if_missing(
            "faster_whisper.audio",
            {{"decode_audio": lambda *a, **kw: None}},
        )
        _stub_if_missing("faster_whisper.vad", {{
            "VadOptions": object,
            "get_speech_timestamps": lambda *a, **kw: [],
        }})
        _stub_if_missing("PIL", {{"Image": object}}, check_attr="Image")
        _stub_if_missing("av", {{"open": None}}, check_attr="open")

        import appdirs
        appdirs.user_config_dir = lambda *args, **kwargs: {str(tmp_path)!r}
    """) + backup_hook + textwrap.dedent(f"""
        import noScribe.main as m
        assert isinstance(m.config, dict)
        assert m.config_error is not None
        assert {expected_fragment!r} in m.config_error
    """)
    return subprocess.run(
        [sys.executable, "-c", child],
        capture_output=True,
        text=True,
        cwd=REPO,
    )


@pytest.mark.parametrize("bad_text", [
    "locale: de\nthreads: 6\nauto_save: 'False\n",
    "auto_save False\n",
    "locale: de\nlast_language: 2026-02-30\n",
])
def test_startup_preserves_broken_config_and_warns(tmp_path, bad_text):
    result = _run_main_import(tmp_path, bad_text)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "config.yml.broken").read_text(encoding="utf-8") == bad_text
    assert (tmp_path / "config.yml").exists()
    assert "config.yml.broken" in result.stderr
    assert result.stderr.count("Could not load config.yml") == 1


def test_startup_does_not_overwrite_broken_config_when_backup_fails(tmp_path):
    bad_text = "locale: de\nauto_save: 'False\n"
    result = _run_main_import(tmp_path, bad_text, fail_backup=True)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "config.yml").read_text(encoding="utf-8") == bad_text
    assert not (tmp_path / "config.yml.broken").exists()
    assert "could not back it up" in result.stderr
