from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from noScribe import main
from noScribe.CTkToolTips import CTkToolTip, option_menu_tooltip_text


def test_option_tooltip_depends_on_actual_label_width():
    label = SimpleNamespace(
        winfo_reqwidth=Mock(return_value=120),
        winfo_width=Mock(return_value=80),
        winfo_ismapped=Mock(return_value=True),
    )
    menu = SimpleNamespace(_text_label=label, get=Mock(return_value="precise (Cohere 2b)"))
    assert option_menu_tooltip_text(menu) == "precise (Cohere 2b)"

    label.winfo_width.return_value = 120
    assert option_menu_tooltip_text(menu) == ""

    # A shorter selected value also fits without widening the menu.
    label.winfo_width.return_value = 80
    label.winfo_reqwidth.return_value = 60
    menu.get.return_value = "German"
    assert option_menu_tooltip_text(menu) == ""


def test_empty_dynamic_tooltip_does_not_open_a_window(monkeypatch):
    toplevel = Mock()
    monkeypatch.setattr("noScribe.CTkToolTips.tk.Toplevel", toplevel)
    tooltip = object.__new__(CTkToolTip)
    tooltip.text = Mock(return_value="")
    tooltip.show_tooltip()
    tooltip.text.assert_called_once_with()
    toplevel.assert_not_called()


@pytest.mark.parametrize("names,expected", [
    ("", "Explanation"),
    ("   ", "Explanation"),
    ("Alice, Bob", "Alice, Bob\n\nExplanation"),
])
def test_speaker_names_tooltip(names, expected, monkeypatch):
    monkeypatch.setattr(main, "t", lambda key: "Explanation")
    app = SimpleNamespace(entry_speaker_names=SimpleNamespace(get=lambda: names))
    assert main.App._speaker_names_tooltip_text(app) == expected
