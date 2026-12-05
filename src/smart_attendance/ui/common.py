"""Small UI helpers shared by the views."""

from __future__ import annotations

import tkinter as tk
from importlib import resources

import ttkbootstrap as tb

from smart_attendance.ui.theme import apply_title_bar, is_dark


def icon_path() -> str:
    return str(resources.files("smart_attendance") / "assets" / "app.ico")


def set_icon(window: tk.Misc) -> None:
    """Apply the app icon and a title bar matching the current theme."""
    try:
        window.iconbitmap(icon_path())
    except tk.TclError:  # e.g. platforms without .ico support
        pass
    apply_title_bar(window, is_dark(window))


def center(window: tk.Toplevel | tk.Tk) -> None:
    window.update_idletasks()
    w, h = window.winfo_width(), window.winfo_height()
    x = (window.winfo_screenwidth() - w) // 2
    y = (window.winfo_screenheight() - h) // 2
    window.geometry(f"+{x}+{y}")


class FormDialog(tb.Toplevel):
    """A modal dialog with labelled entry fields and OK / Cancel buttons.

    `fields` is a list of (key, label, is_secret). After `show()`, the result
    is a dict of the entered values, or None if the dialog was cancelled.
    """

    def __init__(self, parent: tk.Misc, title: str,
                 fields: list[tuple[str, str, bool]]) -> None:
        super().__init__(title=title, resizable=(False, False))
        self.transient(parent)
        set_icon(self)
        self.result: dict[str, str] | None = None

        body = tb.Frame(self, padding=20)
        body.pack(fill="both", expand=True)
        self._vars: dict[str, tk.StringVar] = {}
        first_entry = None
        for row, (key, label, secret) in enumerate(fields):
            tb.Label(body, text=label).grid(row=row, column=0, sticky="e", padx=(0, 10), pady=5)
            var = tk.StringVar()
            entry = tb.Entry(body, textvariable=var, width=32, show="*" if secret else "")
            entry.grid(row=row, column=1, pady=5)
            self._vars[key] = var
            first_entry = first_entry or entry

        buttons = tb.Frame(body)
        buttons.grid(row=len(fields), column=0, columnspan=2, pady=(15, 0))
        tb.Button(buttons, text="OK", width=10, command=self._ok).pack(side="left", padx=5)
        tb.Button(buttons, text="Cancel", width=10, command=self.destroy,
                  bootstyle="secondary").pack(side="left", padx=5)

        self.bind("<Return>", lambda _e: self._ok())
        self.bind("<Escape>", lambda _e: self.destroy())
        center(self)
        if first_entry is not None:
            first_entry.focus_set()

    def _ok(self) -> None:
        self.result = {key: var.get() for key, var in self._vars.items()}
        self.destroy()

    def show(self) -> dict[str, str] | None:
        self.grab_set()
        self.wait_window()
        return self.result
