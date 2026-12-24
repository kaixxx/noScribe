from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

import noScribe.main as main
from noScribe.models import ModelDescriptor, ModelRef
from noScribe.plugins import factory
from noScribe.plugins.factory import register_remote_profiles
from noScribe.plugins.manifest import ExecutionType
from noScribe.plugins.registry import BackendRegistry
from noScribe.plugins.remote_profiles import RemoteBackendProfile
from noScribe.plugins.remote_http import RemoteHttpPlugin


def _model(backend, model_id):
    return ModelDescriptor(ModelRef(backend, model_id), model_id, "test",
                           frozenset({"transcription"}))


@pytest.mark.parametrize("engine,runtime", [
    ("whisper", "CrispASR"), ("cohere_v2", "CrispASR"), ("faster-whisper", "faster-whisper"),
])
def test_model_details_identify_local_runtime_only(engine, runtime):
    backend = "local-faster-whisper" if engine == "faster-whisper" else "local-crispasr"
    local = ModelDescriptor(ModelRef(backend, "special"), "special", engine)
    assert main._model_details(local, "special") == f"special ({runtime})"
    assert main._model_details(_model("remote", "special"), "special (Server)") == "special (Server)"


class Menu:
    def __init__(self, value, values=None):
        self.value = value
        self.values = list(values) if values is not None else []

    def get(self):
        return self.value

    def set(self, value):
        self.value = value

    def configure(self, *, values):
        self.values = values


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(main, "t", lambda key, **kwargs: key)
    models = [_model("local-crispasr", "fast"), _model("local-crispasr", "precise")]
    local = SimpleNamespace(
        manifest=SimpleNamespace(id="local-crispasr", name="Whisper",
                                 execution=SimpleNamespace(type=ExecutionType.BUILTIN)),
        list_models=lambda: models,
    )
    ui_tasks = []
    app = SimpleNamespace(
        inference_backend=BackendRegistry([local]), remote_backend_profiles=(),
        option_menu_whisper_model=Menu("fast"),
        _remote_model_refresh_in_progress=False, _remote_model_refresh_pending=False,
        _remote_models_refreshed_at=float("-inf"), _last_remote_refresh_errors=(),
        _worker_threads=[], _dispatch_ui=ui_tasks.append,
        tabview=Mock(),
        logn=lambda *args, **kwargs: None,
        ui_tasks=ui_tasks,
    )
    app.refresh_remote_models = lambda **kwargs: main.App.refresh_remote_models(app, **kwargs)
    main._update_transcription_model_catalog(app)
    return app


def _finish_refresh(app):
    assert app._worker_threads
    app._worker_threads[0].join(timeout=3)
    assert not app._worker_threads[0].is_alive()
    app.ui_tasks.pop(0)()
    assert not app._remote_model_refresh_in_progress


def test_opening_menu_retries_server_that_was_offline_at_startup(app, monkeypatch):
    state = {"online": False, "attempts": 0}

    class RemotePlugin:
        def __init__(self, profile):
            state["attempts"] += 1
            if not state["online"]:
                raise ConnectionError("offline")
            self.profile = profile
            self.manifest = SimpleNamespace(
                id=profile.id, name=profile.name,
                execution=SimpleNamespace(type=ExecutionType.REMOTE),
            )

        def list_models(self):
            return [_model(self.profile.id, "remote-model")]

        def refresh_models(self):
            state["attempts"] += 1

    monkeypatch.setattr(factory, "RemoteHttpPlugin", RemotePlugin)
    app.remote_backend_profiles = (RemoteBackendProfile(
        id="server", name="Server", driver="noscribe-http-v1",
        url="http://127.0.0.1:8766/noscribe", api_key="test",
    ),)
    assert register_remote_profiles(app.inference_backend, app.remote_backend_profiles)
    assert state["attempts"] == 1

    # First opening still fails. A second opening immediately retries, rather
    # than waiting out the refresh interval after that failed request.
    main._prepare_model_menu(app, app.option_menu_whisper_model)
    _finish_refresh(app)
    assert state["attempts"] == 2
    state["online"] = True
    main._prepare_model_menu(app, app.option_menu_whisper_model)
    _finish_refresh(app)

    assert state["attempts"] == 3
    assert "remote-model (Server)" in app.option_menu_whisper_model.values
    assert app.option_menu_whisper_model.get() == "fast"


def test_missing_last_used_model_prefers_local_precise(app):
    assert main._model_selection_label(app, "server:unavailable") == "precise"
    assert main._model_selection_label(app, "local-crispasr:fast") == "fast"


def test_server_shutdown_removes_models_and_restart_restores_them(app, monkeypatch):
    online = {"server": True, "other-server": True}

    class RemotePlugin(RemoteHttpPlugin):
        def _fetch_models(self):
            if not online[self.profile.id]:
                raise ConnectionError("offline")
            return [_model(self.profile.id, "remote-model")], "test", {"queued_workflows"}, 15.0

    monkeypatch.setattr(factory, "RemoteHttpPlugin", RemotePlugin)
    app.remote_backend_profiles = tuple(RemoteBackendProfile(
        id=backend, name=name, driver="noscribe-http-v1",
        url="http://127.0.0.1:8766/noscribe", api_key="test",
    ) for backend, name in (("server", "Server"), ("other-server", "Other server")))
    assert register_remote_profiles(app.inference_backend, app.remote_backend_profiles) == ()
    main._update_transcription_model_catalog(app)
    plugin = app.inference_backend.get("server")
    app.option_menu_whisper_model.set("remote-model (Server)")

    try:
        online["server"] = False
        main._prepare_model_menu(app, app.option_menu_whisper_model)
        _finish_refresh(app)

        assert "remote-model (Server)" not in app.option_menu_whisper_model.values
        assert "remote-model (Other server)" in app.option_menu_whisper_model.values
        assert "fast" in app.option_menu_whisper_model.values
        assert app.option_menu_whisper_model.get() == "precise"
        assert "server:remote-model" not in app.transcription_models
        assert not plugin.supports_workflows
        assert plugin.manifest.capabilities == frozenset()
        assert len(app.remote_backend_registration_errors) == 1

        online["server"] = True
        main._prepare_model_menu(app, app.option_menu_whisper_model)
        _finish_refresh(app)

        assert "remote-model (Server)" in app.option_menu_whisper_model.values
        assert app.inference_backend.get("server") is plugin
        assert plugin.supports_workflows
        assert plugin.manifest.capabilities == frozenset({"transcription"})
        assert app.remote_backend_registration_errors == ()
        assert app.option_menu_whisper_model.get() == "precise"
    finally:
        for profile in app.remote_backend_profiles:
            app.inference_backend.get(profile.id).close()


def test_refresh_uses_precise_if_selected_model_disappears(app):
    unavailable = _model("server", "remote-model")
    app.transcription_model_options["remote-model (Server)"] = unavailable
    app.transcription_model_labels[str(unavailable.ref)] = "remote-model (Server)"
    app.option_menu_whisper_model.set("remote-model (Server)")
    main._prepare_model_menu(app, app.option_menu_whisper_model)
    _finish_refresh(app)
    assert app.option_menu_whisper_model.get() == "precise"


def test_refresh_preserves_selection_changed_while_request_was_running(app):
    main._prepare_model_menu(app, app.option_menu_whisper_model)
    app.option_menu_whisper_model.set("precise")
    _finish_refresh(app)
    assert app.option_menu_whisper_model.get() == "precise"


def test_no_precise_model_uses_first_available_or_none(app):
    del app.transcription_model_options["precise"]
    del app.transcription_model_labels["local-crispasr:precise"]
    assert main._model_selection_label(app, "server:missing") == "fast"
    app.transcription_model_options.clear()
    app.transcription_model_labels.clear()
    assert main._model_selection_label(app, None) is None


@pytest.mark.parametrize("whisper_installed", [False, True])
def test_standard_models_appear_first_in_menu(app, whisper_installed):
    app.transcription_model_options = {
        "special": _model("local-faster-whisper", "special"),
        "fast": _model("local-crispasr", "fast"),
        "precise (Server)": _model("server", "precise"),
        "precise": _model("local-crispasr", "precise"),
    }
    if whisper_installed:
        app.transcription_model_options[main.WHISPER_LABEL] = _model(
            "local-crispasr", main.WHISPER_MODEL_ID
        )
    assert main._model_menu_values(app) == [
        "precise", "fast", main.WHISPER_LABEL, "special", "precise (Server)",
        "--------------------", "label_add_custom_models", "label_manage_servers",
    ]


def test_language_menu_follows_model(app):
    app.option_menu_language = Menu("Ukrainian", main.languages)
    app.transcription_model_options["fast"] = SimpleNamespace(engine="cohere_v2")
    main._sync_languages(app)
    assert app.option_menu_language.get() == "Auto"
    supported_codes = {
        "auto", "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}
    supported = [name for name, code in main.languages.items() if code in supported_codes]
    unsupported = [name for name, code in main.languages.items() if code not in supported_codes]
    assert app.option_menu_language.values == supported + unsupported
    assert app.option_menu_language.unavailable_languages == frozenset(unsupported)
    app.option_menu_whisper_model.set("precise")
    app.transcription_model_options["precise"] = SimpleNamespace(engine="whisper")
    main._sync_languages(app)
    assert app.option_menu_language.values == list(main.languages)
    assert not app.option_menu_language.unavailable_languages


def test_unavailable_language_shows_hint_without_changing_selection(monkeypatch):
    menu = object.__new__(main.LanguageOptionMenu)
    menu.unavailable_languages = frozenset({"Ukrainian"})
    menu.winfo_toplevel = Mock(return_value=None)
    select = Mock()
    dialog = Mock()
    monkeypatch.setattr(main.ctk.CTkOptionMenu, "_dropdown_callback", select)
    monkeypatch.setattr(main.tk.messagebox, "showinfo", dialog)
    monkeypatch.setattr(main, "t", lambda key, **kwargs: str(kwargs))

    menu._dropdown_callback("Ukrainian")
    select.assert_not_called()
    assert "Ukrainian" in dialog.call_args.kwargs["message"]
    assert main.WHISPER_LABEL in dialog.call_args.kwargs["message"]

    menu._dropdown_callback("German")
    select.assert_called_once_with("German")
    assert dialog.call_count == 1


def test_unavailable_languages_are_grayed_and_can_be_reenabled(monkeypatch):
    menu = object.__new__(main.LanguageOptionMenu)
    menu.unavailable_languages = frozenset({"Ukrainian"})
    menu.cget = lambda key: {"values": ["German", "Ukrainian"],
                            "text_color_disabled": "gray60"}[key]
    menu._apply_appearance_mode = lambda color: color
    menu._dropdown_menu = Mock()
    monkeypatch.setattr(main.ctk.CTkOptionMenu, "_open_dropdown_menu", Mock())
    menu._open_dropdown_menu()
    menu._dropdown_menu.entryconfigure.assert_any_call(
        1, foreground="gray60", activeforeground="gray60"
    )
    menu.unavailable_languages = frozenset()
    menu._open_dropdown_menu()
    menu._dropdown_menu.entryconfigure.assert_any_call(
        1, foreground="", activeforeground=""
    )


def test_declining_whisper_download_preserves_selection(app, monkeypatch):
    monkeypatch.setattr(main.tk.messagebox, "askyesno", lambda **kwargs: False)
    assert main.WHISPER_LABEL in main._model_menu_values(app)
    main.App.install_whisper(app)
    assert not app._worker_threads
    app.tabview.set.assert_not_called()
    assert app.option_menu_whisper_model.get() == "fast"


def test_confirmed_whisper_is_registered_without_restart(app, monkeypatch, tmp_path):
    from noScribe.plugins.factory import create_builtin_registry

    monkeypatch.setattr(main.tk.messagebox, "askyesno", lambda **kwargs: True)
    app.inference_backend = create_builtin_registry({})
    app.user_models_dir = tmp_path
    app.option_menu_language = Menu("German", main.languages)
    app.option_menu_whisper_model.configure = Mock()
    app.logr = Mock()
    app.logn = Mock()
    monkeypatch.setattr(main, "t", lambda key, **kwargs: (
        f"{kwargs['percent']}%" if key == "whisper_download_progress" else key
    ))
    main._update_transcription_model_catalog(app)
    model_path = tmp_path / main.WHISPER.filename

    def download(directory, progress):
        progress(main.WHISPER_SIZE_BYTES // 4 + 1)
        progress(main.WHISPER_SIZE_BYTES // 4 + 2)
        progress(main.WHISPER_SIZE_BYTES // 2 + 1)
        progress(main.WHISPER_SIZE_BYTES)
        return model_path

    install = Mock(side_effect=download)
    monkeypatch.setattr(type(main.WHISPER), "install", install)
    assert main.WHISPER_LABEL in main._model_menu_values(app)
    install.assert_not_called()
    main.App.install_whisper(app)
    app.tabview.set.assert_called_once_with("tab_log")
    source_url = f"https://huggingface.co/{main.WHISPER.repo}/blob/{main.WHISPER.revision}/{main.WHISPER.filename}"
    app.logn.assert_called_once_with(source_url, link=source_url, where="screen")
    app._worker_threads[0].join(timeout=3)
    assert not app._worker_threads[0].is_alive()
    app.logr.assert_called_once_with("0%", where="screen")
    while app.ui_tasks:
        app.ui_tasks.pop(0)()
    install.assert_called_once()
    assert app.logr.call_args_list == [
        call(f"{percent}%", where="screen") for percent in (0, 25, 50, 99, 100)
    ]
    assert app.logn.call_args_list == [
        call(source_url, link=source_url, where="screen"),
        call("whisper_download_complete", "highlight", where="screen"),
    ]
    assert app.option_menu_whisper_model.get() == main.WHISPER_LABEL
    assert main._model_menu_values(app).count(main.WHISPER_LABEL) == 1
    assert "Ukrainian" in app.option_menu_language.values


def test_failed_whisper_download_does_not_report_completion(app, monkeypatch, tmp_path):
    monkeypatch.setattr(main.tk.messagebox, "askyesno", lambda **kwargs: True)
    showerror = Mock()
    monkeypatch.setattr(main.tk.messagebox, "showerror", showerror)
    app.user_models_dir = tmp_path
    app.option_menu_whisper_model.configure = Mock()
    app.logr = Mock()
    app.logn = Mock()

    def download(directory, progress):
        progress(main.WHISPER_SIZE_BYTES)
        raise ValueError("SHA-256 mismatch")

    monkeypatch.setattr(type(main.WHISPER), "install", Mock(side_effect=download))
    main.App.install_whisper(app)
    app._worker_threads[0].join(timeout=3)
    while app.ui_tasks:
        app.ui_tasks.pop(0)()
    app.logn.assert_called_with("whisper_download_failed", "error", where="screen")
    assert app.logr.call_count == 2  # Start and 99%, never 100%.
    showerror.assert_called_once()
    assert app.option_menu_whisper_model.get() == "fast"
