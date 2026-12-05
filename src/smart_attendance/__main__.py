"""Entry point: python -m smart_attendance [--config path]"""

from __future__ import annotations

import argparse
import logging
import sys
import tkinter as tk
from tkinter import messagebox

from smart_attendance.config import load_config
from smart_attendance.face.embedder import FaceEmbedder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="smart-attendance")
    parser.add_argument("--config", help="path to config.toml (default: ./config.toml)")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    logging.getLogger(__name__).info("Data folder: %s", config.data_dir)

    try:
        embedder = FaceEmbedder(config.model_path, use_gpu=config.face.use_gpu)
    except FileNotFoundError as e:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Smart Attendance", str(e))
        root.destroy()
        return 1

    from smart_attendance.ui.app import App  # import Tk UI only once the model is ready

    App(config, embedder).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
