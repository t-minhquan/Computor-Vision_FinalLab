"""Shared research I/O, frozen-split and metric helpers; no plotting or CLI side effects."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from src.emotion_recognition.svm_fer_classifier import EMOTIONS
from src.preprocessing.face_crop import MAX_UPLOAD_BYTES, decode_image, prepare_cropped_face

SEED = 42
BASE = {"gamma": 0.2, "sigma1": 1.0, "sigma2": 4.0, "points": 8, "radius": 1}
SVM = {"kernel": "rbf", "C": 10.0, "gamma": "scale", "class_weight": "balanced"}
TIERS = ("C1", "C2", "C3")
THRESHOLDS = {
    "dark_pixel_below": 40,
    "c1_std_max": 25,
    "c1_shadow_max": 0.05,
    "c3_std_above": 50,
    "c3_shadow_above": 0.25,
}


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_path(data_dir: Path, name: str) -> Path:
    path = (data_dir / name).resolve()
    try:
        path.relative_to(data_dir.resolve())
    except ValueError as exc:
        raise ValueError(f"Prediction file escapes the dataset directory: {name}") from exc
    return path


def read_face(data_dir: Path, name: str) -> np.ndarray:
    with image_path(data_dir, name).open("rb") as stream:
        return prepare_cropped_face(decode_image(stream.read(MAX_UPLOAD_BYTES + 1)))


def assign_tier(std_gray: float, shadow_ratio: float) -> str:
    if (
        not np.isfinite(std_gray)
        or not np.isfinite(shadow_ratio)
        or std_gray < 0
        or not 0 <= shadow_ratio <= 1
    ):
        raise ValueError("Invalid illumination proxy values.")
    if std_gray <= THRESHOLDS["c1_std_max"] and shadow_ratio <= THRESHOLDS["c1_shadow_max"]:
        return "C1"
    if std_gray > THRESHOLDS["c3_std_above"] or shadow_ratio > THRESHOLDS["c3_shadow_above"]:
        return "C3"
    return "C2"


def measure_illumination(face: np.ndarray) -> dict:
    if face.shape != (128, 128) or face.dtype != np.uint8:
        raise ValueError("Expected an unnormalized 128x128 uint8 grayscale face.")
    std_gray = float(np.std(face))
    shadow_ratio = float(np.mean(face < THRESHOLDS["dark_pixel_below"]))
    return {
        "std_gray": std_gray,
        "shadow_ratio": shadow_ratio,
        "mean_gray": float(np.mean(face)),
        "tier": assign_tier(std_gray, shadow_ratio),
    }


def prepare_split(train_dir: Path, max_samples: int) -> tuple[list[dict], list[dict], int]:
    if not train_dir.is_dir() or train_dir.name.lower() in {"test", "validation", "evaluation"}:
        raise ValueError("E2 requires a development TRAIN directory, never the test directory.")
    if max_samples < 0:
        raise ValueError("--max-samples must be nonnegative; 0 means all development images.")
    aliases = {"angry": "anger", "happy": "happiness", "sad": "sadness"}
    folders = [p for p in train_dir.iterdir() if p.is_dir()]
    if len(folders) != 7 or {aliases.get(p.name, p.name) for p in folders} != set(EMOTIONS):
        raise ValueError("Development data must have exactly seven labeled emotion folders.")
    groups = {}
    scanned = 0
    for folder in sorted(folders):
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            scanned += 1
            if scanned % 5000 == 0:
                print(f"Checking development image hashes: {scanned}", flush=True)
            groups.setdefault(digest, []).append(
                {
                    "file": path.relative_to(train_dir).as_posix(),
                    "true_label": aliases.get(folder.name, folder.name),
                    "sha256": digest,
                }
            )
    eligible, excluded = [], []
    for group in groups.values():
        if len({r["true_label"] for r in group}) > 1:
            excluded.extend({**r, "reason": "identical_file_conflicting_labels"} for r in group)
        else:
            eligible.append(group[0])
            excluded.extend({**r, "reason": "identical_file_duplicate"} for r in group[1:])
    labels = [r["true_label"] for r in eligible]
    counts = Counter(labels)
    if set(counts) != set(EMOTIONS) or min(counts.values()) < 2:
        raise ValueError("Need at least two unique images per emotion before splitting.")
    source_unique_images = len(eligible)
    if max_samples and max_samples < len(eligible):
        eligible, _ = train_test_split(
            eligible, train_size=max_samples, stratify=labels, random_state=SEED
        )
    training, validation = train_test_split(
        eligible, test_size=0.2, stratify=[r["true_label"] for r in eligible], random_state=SEED
    )
    rows = sorted(
        [
            {**r, "split": split}
            for split, items in (("train", training), ("validation", validation))
            for r in items
        ],
        key=lambda r: r["file"],
    )
    if any(
        {r["true_label"] for r in rows if r["split"] == s} != set(EMOTIONS)
        for s in ("train", "validation")
    ):
        raise ValueError(
            "Selected subset is too small to include all seven classes in both splits."
        )
    return rows, excluded, source_unique_images


def score_rows(rows: list[dict]) -> dict:
    truth, predicted = [r["true_label"] for r in rows], [r["prediction"] for r in rows]
    return {
        "accuracy": float(accuracy_score(truth, predicted)) if rows else None,
        "macro_f1": float(
            f1_score(truth, predicted, labels=list(EMOTIONS), average="macro", zero_division=0)
        )
        if rows
        else None,
    }


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_csv(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)
