"""Menu 3: attendance summary per day, with CSV export."""

from __future__ import annotations

import tkinter as tk
from datetime import date
from tkinter import filedialog
from typing import TYPE_CHECKING

import ttkbootstrap as tb
from ttkbootstrap.dialogs import Messagebox

from smart_attendance.services.report import daily_report, export_csv
from smart_attendance.ui.common import center, set_icon

if TYPE_CHECKING:
    from smart_attendance.ui.app import App

COLUMNS = (
    ("no", "No", 50, "center"),
    ("nobp", "Student ID", 140, "w"),
    ("name", "Name", 220, "w"),
    ("date", "Date", 110, "center"),
    ("time", "Time", 90, "center"),
    ("status", "Status", 110, "w"),
)


class ReportWindow(tb.Toplevel):
    def __init__(self, app: App) -> None:
        super().__init__(title="Attendance Report", size=(780, 560), minsize=(680, 400))
        set_icon(self)
        self.app = app

        root = tb.Frame(self, padding=16)
        root.pack(fill="both", expand=True)

        tb.Label(root, text="Attendance Report", font=("Segoe UI", 18, "bold")).pack(anchor="w")

        bar = tb.Frame(root)
        bar.pack(fill="x", pady=12)
        tb.Label(bar, text="Date").pack(side="left")
        today = date.today().isoformat()
        dates = sorted(set(app.store.attendance_dates()) | {today}, reverse=True)
        self.date_var = tk.StringVar(value=today)
        combo = tb.Combobox(bar, textvariable=self.date_var, values=dates, width=14)
        combo.pack(side="left", padx=8)
        combo.bind("<<ComboboxSelected>>", lambda _e: self.refresh())
        combo.bind("<Return>", lambda _e: self.refresh())
        tb.Button(bar, text="Show", command=self.refresh).pack(side="left")
        tb.Button(bar, text="Export CSV", command=self.export,
                  bootstyle="secondary").pack(side="right")

        table_frame = tb.Frame(root)
        table_frame.pack(fill="both", expand=True)
        self.table = tb.Treeview(table_frame, columns=[c[0] for c in COLUMNS],
                                 show="headings")
        for key, heading, width, anchor in COLUMNS:
            self.table.heading(key, text=heading, anchor=anchor)
            self.table.column(key, width=width, anchor=anchor)
        scroll = tb.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self.summary = tb.Label(root, text="")
        self.summary.pack(anchor="w", pady=(8, 0))

        self.rows = []
        self.refresh()
        center(self)

    def refresh(self) -> None:
        day = self.date_var.get().strip()
        try:
            date.fromisoformat(day)
        except ValueError:
            Messagebox.show_error("The date must be in YYYY-MM-DD format.", "Attendance Report",
                                  parent=self)
            return
        self.rows = daily_report(self.app.store, day)
        self.table.delete(*self.table.get_children())
        for r in self.rows:
            self.table.insert("", "end", values=(r.no, r.nobp, r.name, r.date,
                                                 r.time or "-", r.status))
        present = sum(r.present for r in self.rows)
        self.summary.configure(text=f"{present} of {len(self.rows)} students present")

    def export(self) -> None:
        if not self.rows:
            Messagebox.show_warning("There is no data to export.", "Attendance Report",
                                    parent=self)
            return
        path = filedialog.asksaveasfilename(
            parent=self, defaultextension=".csv", filetypes=[("CSV", "*.csv")],
            initialfile=f"attendance-{self.rows[0].date}.csv")
        if path:
            export_csv(self.rows, path)
            Messagebox.show_info(f"Saved: {path}", "Attendance Report", parent=self)
