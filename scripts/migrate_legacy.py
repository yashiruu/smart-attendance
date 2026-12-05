"""Import data from the 2023 thesis version into the new data folder.

    python scripts/migrate_legacy.py path\\to\\old\\Data [--config config.toml]

Old layout (Data/):
    mahasiswa.json   {"<nobp>": [{"nobp", "nama", "password"}]}   (plain-text passwords)
    absensi.json     {"d/m/yyyy": [{"<nobp>": {"date", "time": "h:m:s", "ket"}}]}
    Dataset/train/<nobp> - <nama>/*.jpg   enrollment photos
    signature.pkl    ignored: it held only the last photo's embedding per person

What this does:
    - copies the train photos to data/faces/<nobp>/
    - rebuilds each signature from *all* photos with the current model
    - hashes the passwords
    - converts dates and times to ISO (2023-01-28, 15:05:09), keeping "Hadir" only
The old folder is only read, never changed.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from datetime import date, datetime
from pathlib import Path

import cv2

from smart_attendance.auth import hash_password
from smart_attendance.config import load_config
from smart_attendance.face.embedder import FaceEmbedder
from smart_attendance.face.matcher import mean_embedding
from smart_attendance.models import AttendanceRecord, Student
from smart_attendance.storage import JsonStore

log = logging.getLogger("migrate")


def legacy_date(text: str) -> str:
    return datetime.strptime(text, "%d/%m/%Y").date().isoformat()


def legacy_time(text: str) -> str:
    return datetime.strptime(text, "%H:%M:%S").strftime("%H:%M:%S")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("legacy_data", type=Path, help="old Data/ folder")
    parser.add_argument("--config", help="path to config.toml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    config = load_config(args.config)
    store = JsonStore(config.data_dir)
    if store.students_path.exists():
        raise SystemExit(f"{store.students_path} already exists; refusing to overwrite.")

    old = args.legacy_data
    mahasiswa = json.loads((old / "mahasiswa.json").read_text(encoding="utf-8"))
    absensi = json.loads((old / "absensi.json").read_text(encoding="utf-8"))
    train_dirs = {p.name.split(" - ")[0]: p for p in (old / "Dataset" / "train").iterdir()
                  if p.is_dir()}

    records = []
    for day, entries in absensi.items():
        for entry in entries:
            for nobp, value in entry.items():
                if value.get("ket") == "Hadir":
                    records.append(AttendanceRecord(nobp, legacy_date(day),
                                                    legacy_time(value["time"])))
    first_day = min((legacy_date(d) for d in absensi), default=date.today().isoformat())

    embedder = FaceEmbedder(config.model_path, use_gpu=config.face.use_gpu)
    for nobp, [info] in mahasiswa.items():
        folder = train_dirs.get(nobp)
        if folder is None:
            log.warning("No photos for %s, skipped", nobp)
            continue
        photos = sorted(folder.glob("*.jpg"))
        target = store.faces_dir(nobp)
        target.mkdir(parents=True, exist_ok=True)
        faces = []
        for i, photo in enumerate(photos):
            shutil.copy2(photo, target / f"{i:02d}.jpg")
            faces.append(cv2.cvtColor(cv2.imread(str(photo)), cv2.COLOR_BGR2RGB))
        store.save_embedding(nobp, mean_embedding(embedder.embed_many(faces)))
        store.save_student(Student(nobp=nobp, name=info["nama"].strip(),
                                   password_hash=hash_password(info["password"]),
                                   enrolled_on=first_day))
        log.info("%s: %d photos", nobp, len(photos))

    added = sum(store.add_attendance(r) for r in records)
    log.info("Imported %d students and %d attendance records into %s",
             len(store.load_students()), added, store.data_dir)


if __name__ == "__main__":
    main()
