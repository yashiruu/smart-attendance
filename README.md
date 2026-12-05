<p align="center">
  <img src="src/smart_attendance/assets/app.png" width="112" alt="Smart Attendance icon">
</p>

<h1 align="center">Smart Attendance</h1>

<p align="center">
  <a href="https://github.com/yashiruu/smart-attendance/actions/workflows/ci.yml"><img src="https://github.com/yashiruu/smart-attendance/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue" alt="Python 3.11 | 3.12 | 3.13">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

<p align="center">
  A desktop attendance app that recognises students by their face.<br>
  FaceNet embeddings · ONNX Runtime (automatic GPU via DirectML) · Tkinter
</p>

<p align="center">
  <img src="docs/images/main.png" width="420" alt="Main window">
  <img src="docs/images/report.png" width="380" alt="Attendance report">
</p>

This started as my undergraduate thesis project (2022–2023). This repository is a cleaned-up
version: the same three features, rewritten into tested modules, with the bugs from the
original fixed and its accuracy measured.

> The screenshots use made-up students.

## Features

- **Enroll a face**: a student enters their student ID, name and password, then
  takes 30 photos in three poses. A photo can only be taken when exactly one face is in view.
- **Take attendance**: the student enters their student ID and looks at the camera. Attendance is
  recorded after the face matches in 5 frames in a row. If it doesn't match within 15
  seconds, the password works as a fallback.
- **Attendance report**: present/absent per day, with CSV export.
- Camera preview inside the app. Every connected camera is detected at startup and can be
  picked in the main window (the default comes from `[camera] index`).
- Automatic GPU use (any DirectX 12 GPU) with CPU fallback,
  and settings in one `config.toml`.
- Light and dark theme: follows Windows by default, with a toggle in the main window.
- **Developer mode** (`[app] developer_mode = true` in `config.toml`) adds:
  - *Camera Test*: a live camera test that names the faces it recognises and shows the
    distance, fps and detection and embedding times. It has two modes, switchable in the app
    (default set by `[developer] camera_test_mode`): *single* recognises only the largest
    face, as attendance does, and *multi* recognises every face.
  - *Students*: all enrolled students with photo count and attendance rate, plus each
    student's attendance history.

## How it works

```mermaid
flowchart LR
    A[Camera frame] --> B[Haar cascade<br>face detection]
    B --> C[Crop and resize<br>to 160×160]
    C --> D[FaceNet<br>ONNX model]
    D --> E[128-d embedding,<br>L2-normalised]
    E --> F{Distance to the<br>student's signature<br>≤ 0.70?}
    F -- yes, 5 frames in a row --> G[Attendance recorded]
    F -- no --> H[Password fallback]
```

The model is **not retrained** for each student. FaceNet was trained once, on millions of
faces, to map any face to a point in a 128-dimensional space where photos of the same person
land close together. Enrolling a student only stores their *signature*: the average embedding
of their 30 photos. Recognition compares a new face's embedding with that signature. Adding a
student therefore takes seconds and needs no training.

## Results

Measured with [`scripts/evaluate.py`](scripts/evaluate.py) on the thesis dataset: 10 people,
297 enrollment photos and 100 separate test photos (100 genuine pairs and 900 impostor pairs).

| Method | Rank-1 accuracy | EER | Threshold | FAR | FRR |
|---|---|---|---|---|---|
| Thesis version: last photo only, raw embeddings | 99.0% | 2.0% | 7.00 | 0.0% | 14.0% |
| **This version**: mean of all photos, normalised | **99.0%** | **1.0%** | **0.70** | **0.0%** | **3.0%** |

- **FAR** (false accept rate): someone else accepted as the student. For attendance this is the
  costly error, so the threshold is set where no impostor was accepted.
- **FRR** (false reject rate): the student themselves rejected; the password fallback covers this.
- **EER**: the error rate where FAR and FRR are equal.

The thesis version stored only the embedding of the *last* enrollment photo, which is why its
FRR was much higher. Inference takes about 5 ms per face on a laptop RTX 3050 Ti.

<p align="center">
  <img src="docs/evaluation/distances.png" width="49%" alt="Distance distributions">
  <img src="docs/evaluation/far_frr.png" width="49%" alt="FAR and FRR curves">
</p>

## Getting started

Requires Windows and Python 3.11+. It also runs on CPU, without a GPU.

```powershell
git clone https://github.com/yashiruu/smart-attendance.git
cd smart-attendance
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

**Get the model.** The FaceNet weights are not included (see [Pretrained model](#pretrained-model)).
Download `facenet_keras.h5` from the link in
[nyoki-mtl/keras-facenet](https://github.com/nyoki-mtl/keras-facenet), then convert it once
to ONNX in a separate environment (TensorFlow is only needed for this step):

```powershell
py -3.10 -m venv .venv-convert
.venv-convert\Scripts\python -m pip install -r scripts\requirements-convert.txt
.venv-convert\Scripts\python scripts\convert_facenet.py path\to\facenet_keras.h5
```

This writes `models/facenet.onnx` and checks that its output matches the Keras model.

**Run the app:**

```powershell
.venv\Scripts\python -m smart_attendance
```

Optionally, copy `config.example.toml` to `config.toml` to change the camera index, threshold,
poses or data folder.

## Project structure

```
src/smart_attendance/
├── config.py          settings from config.toml
├── models.py          Student, AttendanceRecord, ReportRow
├── auth.py            password hashing (PBKDF2)
├── camera.py          webcam access
├── evaluation.py      FAR / FRR / EER metrics
├── face/              detector (Haar), embedder (ONNX), matcher (distances)
├── storage/           JSON + NPZ files with atomic writes
├── services/          enrollment, attendance, report (no UI, unit-tested)
└── ui/                ttkbootstrap windows and the in-app camera view
scripts/
├── convert_facenet.py Keras .h5 → ONNX
├── evaluate.py        accuracy report and threshold selection
├── migrate_legacy.py  import data from the thesis version
└── make_icon.py       draws the app icon
tests/                 pytest suite
```

The UI never reads files or runs the model directly. The logic lives in `services/` and can be
tested without a camera or a window.

Run the tests with `.venv\Scripts\python -m pytest`.

## Data and privacy

Everything stays on the computer: `data/` holds the enrollment photos, face signatures and
attendance records, and is excluded from git. Passwords are stored as salted PBKDF2 hashes.

## Limitations

- **Small evaluation set.** 10 people is far too few for general claims, and the threshold was
  chosen on the same test photos it is evaluated on, so the numbers above are optimistic.
- **Simple face detector.** The Haar cascade misses faces that are turned, tilted or poorly lit.
  It also pins OpenCV below version 5, which dropped Haar cascades.
- **No liveness check.** A printed photo of a student could pass verification.
- **Dataset of the pretrained model.** FaceNet was trained on MS-Celeb-1M, which Microsoft
  withdrew in 2019 over consent concerns about the people in it.

## Background and roadmap

During the thesis I first trained my own CNN as a classifier, with one output per student. With
only ten people's photos its accuracy stayed low, and every new student would have meant
retraining. That led me to FaceNet, whose last layer outputs an embedding instead of a class,
so new people can be added without training.

Next, using the evaluation script above as a common benchmark:

1. Revisit the original **CNN classifier** and report its numbers honestly.
2. Train my own **CNN with an embedding output** (FaceNet-style) and compare all three models.

## Pretrained model

- FaceNet implementation and training by David Sandberg:
  [davidsandberg/facenet](https://github.com/davidsandberg/facenet)
- Keras conversion by Hiroki Taniai: [nyoki-mtl/keras-facenet](https://github.com/nyoki-mtl/keras-facenet)

The weights are not redistributed here. `scripts/convert_facenet.py` rebuilds the Keras model
from its stored configuration, because the original file contains Python 3.6 bytecode that
newer Python versions cannot load.

## License

[MIT](LICENSE) © 2022–2026 Yasir Chaniago. The pretrained FaceNet model is not covered by this
license.
