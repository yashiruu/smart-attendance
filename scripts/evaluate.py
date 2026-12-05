"""Measure how well a face model recognises people, and pick the match threshold.

    python scripts/evaluate.py path\\to\\Dataset [--model facenet] [--out docs/evaluation]

The dataset folder holds `train/` and `test/`, each with one sub-folder per person
named "<nobp>" or "<nobp> - <name>". Train photos build each person's signature,
the same way enrollment does; test photos are the probes. All images must
already be face crops (any size; they are resized to 160x160).

Two methods are compared:
    current  signature = normalised mean of all train photos, normalised distances
    thesis   signature = raw embedding of the last train photo, threshold 7
             (how the 2023 version worked; see bug B1 in the cleanup notes)

Writes results.json, distances.png and far_frr.png. These contain only numbers,
no faces or names.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from smart_attendance.config import load_config  # noqa: E402
from smart_attendance.evaluation import curve, evaluate, pair_distances  # noqa: E402
from smart_attendance.face.embedder import FaceEmbedder  # noqa: E402
from smart_attendance.face.matcher import mean_embedding  # noqa: E402

THESIS_THRESHOLD = 7.0


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def load_split(root: Path) -> dict[str, list[np.ndarray]]:
    """Face crops (RGB) per NoBP."""
    people: dict[str, list[np.ndarray]] = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        nobp = folder.name.split(" - ")[0].strip()
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() in IMAGE_SUFFIXES:
                image = cv2.imread(str(f))
                if image is None:
                    raise SystemExit(f"Cannot read image: {f}")
                people.setdefault(nobp, []).append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return people


def fmt_pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="folder containing train/ and test/")
    parser.add_argument("--model", help="model name in models/ (default: from config)")
    parser.add_argument("--config", help="path to config.toml")
    parser.add_argument("--out", type=Path, default=Path("docs/evaluation"))
    args = parser.parse_args()

    config = load_config(args.config)
    model = args.model or config.face.model
    embedder = FaceEmbedder(config.models_dir / f"{model}.onnx", use_gpu=config.face.use_gpu)

    train = load_split(args.dataset / "train")
    test = load_split(args.dataset / "test")
    missing = set(test) - set(train)
    if missing:
        raise SystemExit(f"Test people without train photos: {sorted(missing)}")

    start = time.perf_counter()
    raw_train = {n: embedder.embed_many(faces, normalize=False) for n, faces in train.items()}
    labels = [n for n, faces in test.items() for _ in faces]
    raw_probes = np.concatenate([embedder.embed_many(faces, normalize=False)
                                 for faces in test.values()])
    n_images = sum(map(len, train.values())) + len(labels)
    ms_per_image = 1000 * (time.perf_counter() - start) / n_images

    # Current method.
    probes = raw_probes / np.linalg.norm(raw_probes, axis=1, keepdims=True)
    signatures = {n: mean_embedding(e) for n, e in raw_train.items()}
    current = evaluate(probes, labels, signatures, config.face.threshold)
    genuine, impostor = pair_distances(probes, labels, signatures)

    # Thesis method: raw embedding of the last photo only.
    thesis_sigs = {n: e[-1] for n, e in raw_train.items()}
    thesis = evaluate(raw_probes, labels, thesis_sigs, THESIS_THRESHOLD)

    args.out.mkdir(parents=True, exist_ok=True)
    results = {
        "model": model,
        "device": embedder.device,
        "ms_per_image": round(ms_per_image, 2),
        "people": len(train),
        "train_images": sum(map(len, train.values())),
        "test_images": len(labels),
        "current": current.to_dict(),
        "thesis": thesis.to_dict(),
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_distances(genuine, impostor, current, args.out / "distances.png")
    plot_far_frr(genuine, impostor, current, args.out / "far_frr.png")

    print(f"\nModel {model} on {embedder.device}, {ms_per_image:.1f} ms/image")
    print(f"{len(train)} people, {results['train_images']} train / {len(labels)} test images, "
          f"{current.genuine_pairs} genuine / {current.impostor_pairs} impostor pairs\n")
    print("| Method | Rank-1 | EER | Threshold | FAR | FRR |")
    print("|---|---|---|---|---|---|")
    for name, r in (("Thesis (last photo, raw)", thesis), ("Current (mean, normalised)", current)):
        p = r.configured_point
        print(f"| {name} | {fmt_pct(r.rank1_accuracy)} | {fmt_pct(r.eer)} | "
              f"{p.threshold:.2f} | {fmt_pct(p.far)} | {fmt_pct(p.frr)} |")
    z = current.zero_far_point
    print(f"\nCurrent method: EER threshold {current.eer_point.threshold:.3f}; "
          f"zero-FAR threshold {z.threshold:.3f} (FRR {fmt_pct(z.frr)})")
    print(f"Wrote {args.out / 'results.json'}, distances.png, far_frr.png")


def plot_distances(genuine, impostor, report, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    bins = np.linspace(0, max(genuine.max(), impostor.max()) * 1.05, 50)
    ax.hist(impostor, bins=bins, alpha=0.65, color="#E4572E", density=True,
            label=f"Impostor (different person, n={impostor.size})")
    ax.hist(genuine, bins=bins, alpha=0.65, color="#2E86AB", density=True,
            label=f"Genuine (same person, n={genuine.size})")
    for point, style, name in ((report.configured_point, "-", "configured"),
                               (report.eer_point, "--", "EER"),
                               (report.zero_far_point, ":", "zero FAR")):
        ax.axvline(point.threshold, color="#222", linestyle=style,
                   label=f"{name} threshold {point.threshold:.2f}")
    ax.set_xlabel("Distance between normalised embeddings")
    ax.set_ylabel("Density")
    ax.set_title("Genuine vs impostor distances")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_far_frr(genuine, impostor, report, path: Path) -> None:
    thresholds, far, frr = curve(genuine, impostor, np.linspace(0, 1.6, 400))
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    ax.plot(thresholds, 100 * far, color="#E4572E", label="FAR (impostor accepted)")
    ax.plot(thresholds, 100 * frr, color="#2E86AB", label="FRR (genuine rejected)")
    ax.axvline(report.configured_point.threshold, color="#222",
               label=f"configured threshold {report.configured_point.threshold:.2f}")
    ax.scatter([report.eer_point.threshold], [100 * report.eer], color="#222", zorder=3,
               label=f"EER {100 * report.eer:.1f}%")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Error rate (%)")
    ax.set_title("FAR and FRR by threshold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
