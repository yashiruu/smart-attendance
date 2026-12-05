from smart_attendance.ui import theme


def test_resolve_theme(monkeypatch):
    monkeypatch.setattr(theme, "system_prefers_dark", lambda: True)
    assert theme.resolve_theme("system") == theme.DARK_THEME
    assert theme.resolve_theme("light") == theme.LIGHT_THEME
    monkeypatch.setattr(theme, "system_prefers_dark", lambda: False)
    assert theme.resolve_theme("system") == theme.LIGHT_THEME
    assert theme.resolve_theme("dark") == theme.DARK_THEME
