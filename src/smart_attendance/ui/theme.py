"""Light / dark theme selection."""

from __future__ import annotations

import sys

LIGHT_THEME = "bootstrap-light"
DARK_THEME = "bootstrap-dark"


def system_prefers_dark() -> bool:
    """True when Windows is set to dark mode for apps. False elsewhere or if unknown."""
    if sys.platform != "win32":
        return False
    try:
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
        )
        with key:
            value, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
        return value == 0
    except OSError:
        return False


def apply_title_bar(window, dark: bool) -> None:
    """Make the native Windows title bar match the theme (Windows 10 20H1+)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
        value = ctypes.c_int(1 if dark else 0)
        DWMWA_USE_IMMERSIVE_DARK_MODE = 20
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, ctypes.byref(value), ctypes.sizeof(value))
        # Ask Windows to redraw the frame so the change shows immediately.
        SWP_NOSIZE, SWP_NOMOVE, SWP_NOZORDER, SWP_FRAMECHANGED = 0x1, 0x2, 0x4, 0x20
        ctypes.windll.user32.SetWindowPos(
            hwnd, 0, 0, 0, 0, 0, SWP_NOSIZE | SWP_NOMOVE | SWP_NOZORDER | SWP_FRAMECHANGED)
    except (OSError, AttributeError):
        pass


def is_dark(window) -> bool:
    return window.winfo_toplevel().tk.call("ttk::style", "theme", "use") == DARK_THEME


def resolve_theme(setting: str) -> str:
    """Map the config value ("light", "dark", "system") to a ttkbootstrap theme name."""
    if setting == "dark" or (setting == "system" and system_prefers_dark()):
        return DARK_THEME
    return LIGHT_THEME
