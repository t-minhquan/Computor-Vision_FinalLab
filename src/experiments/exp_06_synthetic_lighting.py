"""E6: original plus three fixed synthetic lighting conditions, with resumable chunks."""

import argparse
import csv
import gc
import json
import platform
from collections import Counter
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.emotion_recognition.svm_fer_classifier import (
    BASELINE_MODEL_PATH,
    DEFAULT_MODEL_PATH,
    EMOTIONS,
    FEATURE_SPECS,
    load_classifier,
)
from src.experiment_utils import (
    SEED,
    file_hash,
    read_face,
    save_csv,
    save_json,
    score_rows,
)
from src.experiments.exp_04_failure import select_test
from src.pipeline import extract_features

CONDITIONS = ("original", "uniform_dim", "soft_side_light", "backlight_proxy")
FAILED = "processing_error"
FORMULAS = {
    "original": "I.copy()",
    "uniform_dim": "round_even(0.5 * I)",
    "soft_side_light": "round_even(I * linspace(0.25, 1.0, 128)[x])",
    "backlight_proxy": "round_even(clip(I * (0.25 + 0.5 * (u*u+v*v)/2) + 20, 0, 255)); u,v=linspace(-1,1,128)",
}


def transform(face: np.ndarray, condition: str) -> np.ndarray:
    if face.shape != (128, 128) or face.dtype != np.uint8:
        raise ValueError("Expected 128x128 uint8 grayscale input.")
    if condition == "original":
        return face.copy()
    image = face.astype(np.float64)
    if condition == "uniform_dim":
        image *= 0.5
    elif condition == "soft_side_light":
        image *= np.linspace(0.25, 1.0, 128)[None, :]
    elif condition == "backlight_proxy":
        u = np.linspace(-1.0, 1.0, 128)
        radius_squared = (u[:, None] ** 2 + u[None, :] ** 2) / 2
        image = image * (0.25 + 0.5 * radius_squared) + 20
    else:
        raise ValueError(f"Unknown condition: {condition}")
    return np.rint(image).clip(0, 255).astype(np.uint8)


def cached_chunk(path: Path, samples: list[dict]) -> list[dict] | None:
    marker = path.with_suffix(".json")
    if not marker.exists():
        return None
    saved = json.loads(marker.read_text(encoding="utf-8"))
    if not path.is_file() or file_hash(path) != saved["sha256"]:
        raise ValueError(f"Chunk missing or modified: {path}")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    def identities(items):
        return [(r["file"], r["true_label"], r["sha256"]) for r in items]
    if identities(rows) != identities(samples) or saved["rows"] != len(samples):
        raise ValueError(f"Chunk coverage mismatch: {path}")
    if any(r["prediction"] not in (*EMOTIONS, FAILED)
           or bool(r["error"]) != (r["prediction"] == FAILED) for r in rows):
        raise ValueError(f"Invalid chunk predictions: {path}")
    if score_rows(rows) != saved["metrics"]:
        raise ValueError(f"Chunk metrics mismatch: {path}")
    return rows


def predict_chunk(classifier, kind: str, samples: list[dict], faces: list,
                  errors: list[str], condition: str) -> list[dict]:
    rows = [{**sample, "prediction": FAILED, "error": error, "actual_mean_gray": ""}
            for sample, error in zip(samples, errors, strict=True)]
    good = [i for i, error in enumerate(errors) if not error]
    for start in range(0, len(good), 64):
        indices = good[start:start + 64]
        images = [transform(faces[i], condition) for i in indices]
        features = np.stack([extract_features(image, feature_type=kind) for image in images])
        predictions = classifier.predict(features)
        if any(str(label) not in EMOTIONS for label in predictions):
            raise ValueError("Model returned an invalid emotion label.")
        for i, image, prediction in zip(indices, images, predictions, strict=True):
            rows[i].update(prediction=str(prediction), actual_mean_gray=float(image.mean()))
    return rows


def summarize(rows: list[dict]) -> dict:
    truth, predicted = [r["true_label"] for r in rows], [r["prediction"] for r in rows]
    return {"images": len(rows), "failed_images": sum(r["prediction"] == FAILED for r in rows),
            **score_rows(rows), "predicted_counts": dict(Counter(predicted)),
            "per_class": classification_report(truth, predicted, labels=list(EMOTIONS),
                                                output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(truth, predicted, labels=[*EMOTIONS, FAILED])[
                :len(EMOTIONS)].tolist()}


def write_outputs(output: Path, data_dir: Path, samples: list[dict], results: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    x = np.arange(len(CONDITIONS))
    for ax, metric in zip(axes, ("accuracy", "macro_f1"), strict=True):
        for kind, offset in (("lbp", -0.18), ("hog", 0.18)):
            ax.bar(x + offset, [r[metric] for r in results if r["model"] == kind],
                   width=0.36, label=kind.upper())
        ax.set_xticks(x, CONDITIONS, rotation=15)
        ax.set(ylim=(0, 1), title=metric)
        ax.legend()
    fig.savefig(output / "lighting_metrics.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(len(EMOTIONS), len(CONDITIONS), figsize=(10, 14), layout="constrained")
    examples = []
    for row_index, label in enumerate(EMOTIONS):
        sample = next(s for s in samples if s["true_label"] == label)
        examples.append(sample)
        try:
            face = read_face(data_dir, sample["file"])
        except (ValueError, OSError):
            face = None
        for ax, condition in zip(axes[row_index], CONDITIONS, strict=True):
            if face is not None:
                ax.imshow(transform(face, condition), cmap="gray", vmin=0, vmax=255)
            else:
                ax.text(0.5, 0.5, "Read error", ha="center")
            ax.set_title(f"{label} / {condition}", fontsize=8)
            ax.axis("off")
    fig.savefig(output / "lighting_examples.png", dpi=130)
    plt.close(fig)
    save_json(output / "example_sources.json", examples)
    lines = ["# E6 — Ba biến đổi ánh sáng tổng hợp trên FER2013", "",
             (f"Mỗi model được đánh giá trên cùng {len(samples)} ảnh × 4 trạng thái. "
              "Không train lại; không thay E1–E4 hoặc ảnh thật."), "",
             "| Model | Trạng thái | N | Lỗi | Accuracy | Macro F1 | Δ F1 so ảnh gốc (điểm %) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for result in results:
        lines.append(f"| {result['model']} | {result['condition']} | {result['images']} | "
                     f"{result['failed_images']} | {result['accuracy']:.2%} | "
                     f"{result['macro_f1']:.2%} | {result['delta_macro_f1_pp']:+.2f} |")
    lines += ["", "![So sánh chỉ số](lighting_metrics.png)", "",
              "![Ví dụ cố định: ảnh đầu tiên theo tên file của từng lớp](lighting_examples.png)", "",
              "## Giao thức", "",
              "- Công thức, thời gian, model/source/dataset hash và môi trường: [protocol.json](protocol.json).",
              "- Chỉ số tính từ toàn bộ dự đoán đã ghép, không trung bình điểm các chunk.",
              "- Các ảnh đọc lỗi tính sai trong accuracy và false negative của lớp thật.",
              "- Ảnh đã cắt mặt được đưa về xám 128×128; không dùng Haar. Hai model dùng cùng biến đổi.",
              "- Backlight proxy chỉ là nhiễu cường độ nhân tạo; không phải mô phỏng vật lý ngược sáng.",
              "- Ảnh gốc không được xác nhận là sáng đều; tên original chỉ nghĩa không thêm biến đổi.",
              "- Hệ số chốt trước khi đo; không suy ra lux hoặc chỉnh tham số để tăng điểm test.",
              "- FER2013 test đã được xem trước; đây là đánh giá bổ sung, không phải holdout mới.",
              "- Không dùng kết quả này để tuyên bố ba điều kiện ánh sáng thật đã được kiểm chứng trên FER2013.",
              "- Không sửa ngược báo cáo cũ: thời gian của lượt đo mới được ghi riêng."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(data_dir: Path, output: Path, *, chunk_size: int = 250, max_samples: int = 0,
        resume: bool = False, models: dict[str, Path] | None = None) -> dict:
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")
    if output.exists() and not resume:
        raise FileExistsError(f"Refusing to overwrite results: {output}")
    if resume and not output.is_dir():
        raise ValueError("Resume requires an existing run directory.")
    models = models if models is not None else {"lbp": DEFAULT_MODEL_PATH, "hog": BASELINE_MODEL_PATH}
    if set(models) != {"lbp", "hog"} or any(not p.is_file() for p in models.values()):
        raise ValueError("Both frozen LBP and HOG model files are required.")
    samples, total = select_test(data_dir, max_samples)
    source_files = [Path(__file__), Path("src/experiments/exp_04_failure.py"),
                    Path("src/experiment_utils.py"), Path("src/pipeline.py"),
                    Path("src/emotion_recognition/svm_fer_classifier.py"),
                    *sorted(Path("src/preprocessing").glob("*.py")),
                    *sorted(Path("src/feature_extraction").glob("*.py"))]
    saved_protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8")) if resume else None
    created_at = saved_protocol["created_at"] if saved_protocol else datetime.now().astimezone().isoformat()
    protocol = {"version": 1, "created_at": created_at, "data_dir": str(data_dir.resolve()), "seed": SEED,
                "max_samples": max_samples, "total_available_images": total,
                "chunk_size": chunk_size, "samples": samples, "formulas": FORMULAS,
                "rounding": "numpy.rint ties-to-even; clip 0..255; uint8",
                "models": {k: {"path": str(p.resolve()), "sha256": file_hash(p),
                               "feature_version": FEATURE_SPECS[k][1]} for k, p in models.items()},
                "source_sha256": {str(p): file_hash(p) for p in source_files},
                "environment": {"python": platform.python_version(), **{
                    p: version(p) for p in ("numpy", "scikit-learn", "scipy", "joblib", "Pillow",
                                           "opencv-python-headless", "matplotlib")}}}
    if resume:
        if saved_protocol != protocol:
            raise ValueError("Resume protocol mismatch: inputs, models, source, settings or environment changed.")
    else:
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "protocol.json", protocol)
        save_json(output / "status.json", {"status": "running", "started_at": created_at})
        save_csv(output / "samples.csv", samples)
    print(f"E6: {len(samples)}/{total} images; chunk={chunk_size}; 2 models x 4 states; no fit.", flush=True)
    results = []
    for kind in ("lbp", "hog"):
        classifier = None
        collected = {c: [] for c in CONDITIONS}
        try:
            for start in range(0, len(samples), chunk_size):
                chunk = samples[start:start + chunk_size]
                paths = {c: output / "chunks" / kind / c / f"{start:06d}.csv" for c in CONDITIONS}
                cached = {c: cached_chunk(p, chunk) for c, p in paths.items()}
                missing = [c for c in CONDITIONS if cached[c] is None]
                if missing:
                    if classifier is None:
                        classifier = load_classifier(models[kind], feature_type=kind)
                    faces, errors = [], []
                    for sample in chunk:
                        try:
                            faces.append(read_face(data_dir, sample["file"]))
                            errors.append("")
                        except (ValueError, OSError) as exc:
                            faces.append(None)
                            errors.append(str(exc) or type(exc).__name__)
                    for condition in missing:
                        rows = predict_chunk(classifier, kind, chunk, faces, errors, condition)
                        path = paths[condition]
                        path.parent.mkdir(parents=True, exist_ok=True)
                        save_csv(path, rows)
                        save_json(path.with_suffix(".json"), {"rows": len(rows), "sha256": file_hash(path),
                                                             "metrics": score_rows(rows)})
                        cached[condition] = rows
                for condition in CONDITIONS:
                    collected[condition].extend(cached[condition])
                print(f"{kind}: {start + len(chunk)}/{len(samples)} x 4 states committed "
                      f"({len(missing)} new chunks).", flush=True)
            reference = score_rows(collected["original"])
            for condition, rows in collected.items():
                if [r["file"] for r in rows] != [r["file"] for r in samples]:
                    raise ValueError("Aggregated predictions do not cover samples exactly once.")
                save_csv(output / f"predictions_{kind}_{condition}.csv", rows)
                result = {"model": kind, "condition": condition, **summarize(rows)}
                for metric in ("accuracy", "macro_f1"):
                    result[f"delta_{metric}_pp"] = 100 * (result[metric] - reference[metric])
                results.append(result)
                save_json(output / f"result_{kind}_{condition}.json", result)
                matrix = result["confusion_matrix"]
                save_csv(output / f"confusion_{kind}_{condition}.csv", [
                    {"true_label": label, **dict(zip([*EMOTIONS, FAILED], values, strict=True))}
                    for label, values in zip(EMOTIONS, matrix, strict=True)])
        finally:
            del classifier
            gc.collect()
    if any(file_hash(data_dir / s["file"]) != s["sha256"] for s in samples):
        raise ValueError("Dataset changed during evaluation; results are not marked complete.")
    if any(file_hash(models[k]) != info["sha256"] for k, info in protocol["models"].items()):
        raise ValueError("Model changed during evaluation; results are not marked complete.")
    summary = {"images": len(samples), "prediction_count": len(samples) * 8,
               "models_retrained": False, "feature_dimensions": {"lbp": 3776, "hog": 1764},
               "results": results, "protocol": "protocol.json"}
    save_csv(output / "metrics.csv", [{k: r[k] for k in (
        "model", "condition", "images", "failed_images", "accuracy", "macro_f1",
        "delta_accuracy_pp", "delta_macro_f1_pp")} for r in results])
    write_outputs(output, data_dir, samples, results)
    save_json(output / "summary.json", summary)
    status = json.loads((output / "status.json").read_text(encoding="utf-8"))
    save_json(output / "status.json", {**status, "status": "complete",
                                      "finished_at": datetime.now().astimezone().isoformat()})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/test"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=250)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, chunk_size=args.chunk_size,
        max_samples=args.max_samples, resume=args.resume)


if __name__ == "__main__":
    main()
