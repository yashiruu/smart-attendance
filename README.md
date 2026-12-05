# Smart Attendance

Face-recognition attendance desktop app. Work in progress: the 2023 thesis version is being cleaned up.

## Getting started (development)

Requires Python 3.11+ on Windows (GPU via DirectML is used automatically when available).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
copy config.example.toml config.toml        # optional; defaults work without it
.venv\Scripts\python -m smart_attendance
```

The app needs `models/facenet.onnx`. Create it once with `scripts/convert_facenet.py`
(see the instructions at the top of that file).

Data from the 2023 thesis version can be imported with `scripts/migrate_legacy.py`.

Run the tests with `.venv\Scripts\python -m pytest`.

## Pretrained model

Smart Attendance uses a pretrained **FaceNet** model as its feature extractor:

- FaceNet implementation and training by David Sandberg — [davidsandberg/facenet](https://github.com/davidsandberg/facenet) (trained on MS-Celeb-1M)
- Keras conversion by Hiroki Taniai — [nyoki-mtl/keras-facenet](https://github.com/nyoki-mtl/keras-facenet)

The model weights are not redistributed in this repository.
