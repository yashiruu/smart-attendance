"""Developer menu: enrolled students and each student's attendance history."""

from __future__ import annotations

from typing import TYPE_CHECKING

import ttkbootstrap as tb

from smart_attendance.services.report import student_history, student_summaries
from smart_attendance.ui.common import center, set_icon

if TYPE_CHECKING:
    from smart_attendance.ui.app import App

STUDENT_COLUMNS = (
    ("nobp", "Student ID", 130, "w"),
    ("name", "Name", 200, "w"),
    ("enrolled", "Enrolled", 100, "center"),
    ("photos", "Photos", 60, "center"),
    ("present", "Present", 70, "center"),
    ("rate", "Attendance", 90, "center"),
)
HISTORY_COLUMNS = (
    ("date", "Date", 105, "center"),
    ("time", "Time", 85, "center"),
    ("status", "Status", 115, "w"),
)


def _table(parent, columns, height):
    frame = tb.Frame(parent)
    table = tb.Treeview(frame, columns=[c[0] for c in columns], show="headings",
                        height=height, selectmode="browse")
    for key, heading, width, anchor in columns:
        table.heading(key, text=heading, anchor=anchor)
        table.column(key, width=width, anchor=anchor)
    scroll = tb.Scrollbar(frame, orient="vertical", command=table.yview)
    table.configure(yscrollcommand=scroll.set)
    table.pack(side="left", fill="both", expand=True)
    scroll.pack(side="right", fill="y")
    return frame, table


class StudentsWindow(tb.Toplevel):
    def __init__(self, app: App) -> None:
        super().__init__(title="Students", size=(1120, 580), minsize=(1000, 420))
        set_icon(self)
        self.app = app

        root = tb.Frame(self, padding=16)
        root.pack(fill="both", expand=True)
        header = tb.Frame(root)
        header.pack(fill="x")
        tb.Label(header, text="Students", font=("Segoe UI", 18, "bold")).pack(side="left")
        tb.Button(header, text="Reload", bootstyle="secondary",
                  command=self.refresh).pack(side="right")
        self.summary = tb.Label(root, text="")
        self.summary.pack(anchor="w", pady=(4, 10))

        panes = tb.Frame(root)
        panes.pack(fill="both", expand=True)
        left = tb.Frame(panes)
        left.pack(side="left", fill="both", expand=True)
        right = tb.Frame(panes)
        right.pack(side="left", fill="y", padx=(16, 0))

        tb.Label(left, text="Enrolled students", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        frame, self.students = _table(left, STUDENT_COLUMNS, height=16)
        frame.pack(fill="both", expand=True, pady=(4, 0))
        self.students.bind("<<TreeviewSelect>>", lambda _e: self.show_history())

        self.history_title = tb.Label(right, text="Attendance history",
                                      font=("Segoe UI", 10, "bold"))
        self.history_title.pack(anchor="w")
        frame, self.history = _table(right, HISTORY_COLUMNS, height=16)
        frame.pack(fill="both", expand=True, pady=(4, 0))

        self.refresh()
        center(self)

    def refresh(self) -> None:
        summaries = student_summaries(self.app.store)
        self.students.delete(*self.students.get_children())
        self.history.delete(*self.history.get_children())
        for s in summaries:
            rate = "-" if s.attendance_rate is None else f"{100 * s.attendance_rate:.0f}%"
            self.students.insert("", "end", iid=s.nobp, values=(
                s.nobp, s.name, s.enrolled_on, s.photos,
                f"{s.present_days}/{s.total_days}", rate))
        days = len(self.app.store.attendance_dates())
        self.summary.configure(
            text=f"{len(summaries)} students · {days} attendance days recorded · "
                 f"select a student to see their history")
        self.history_title.configure(text="Attendance history")
        if summaries:
            self.students.selection_set(summaries[0].nobp)

    def show_history(self) -> None:
        selected = self.students.selection()
        if not selected:
            return
        nobp = selected[0]
        rows = student_history(self.app.store, nobp)
        self.history.delete(*self.history.get_children())
        for r in rows:
            self.history.insert("", "end", values=(r.date, r.time or "-", r.status))
        name = rows[0].name if rows else self.students.set(nobp, "name")
        self.history_title.configure(text=f"History: {name}")
