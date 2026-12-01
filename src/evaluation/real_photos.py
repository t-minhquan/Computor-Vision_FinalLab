"""Evaluate frozen LBP/HOG models on condition/Pxx_emotion_take real photos."""

import argparse
import gc
import json
import platform
import re
from collections import Counter
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix

from src.emotion_recognition.svm_fer_classifier import (
    BASELINE_MODEL_PATH,
    DEFAULT_MODEL_PATH,
    EMOTIONS,
    load_classifier,
    predict_emotion,
)
from src.experiment_utils import file_hash, save_json, score_rows, write_csv
from src.pipeline import extract_features
from src.preprocessing.face_crop import MAX_IMAGE_PIXELS, FaceDetector

CONDITIONS = ("even_light", "side_light", "backlight")
FAILED = "processing_error"


def inventory(root: Path) -> list[dict]:
    if not root.is_dir():
        raise ValueError(f"Photo directory not found: {root}")
    rows, seen = [], {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        relative = path.relative_to(root)
        match = re.fullmatch(r"(P(?:\d+|o\d+))_([a-z]+)_(\d+)", path.stem)
        if len(relative.parts) != 2 or relative.parts[0] not in CONDITIONS or not match:
            raise ValueError(f"Expected condition/Pxx_emotion_take.jpg: {relative}")
        subject, label, take = match.groups()
        if label not in EMOTIONS:
            raise ValueError(f"Unknown emotion in filename: {relative}")
        # Preserve the filename and record the known letter-o typo, never rename originals.
        normalized = "P" + subject[1:].replace("o", "0").zfill(2)
        digest = file_hash(path)
        prior = seen.get(digest)
        if prior and prior["true_label"] != label:
            raise ValueError(f"Identical images have conflicting labels: {relative}")
        row = {"file": relative.as_posix(), "condition": relative.parts[0],
               "subject": normalized, "source_subject": subject, "take": take,
               "true_label": label, "sha256": digest,
               "duplicate_of": prior["file"] if prior else ""}
        rows.append(row)
        seen.setdefault(digest, row)
    if not rows:
        raise ValueError("No JPEG/PNG real photos found.")
    return rows


def prepare_photo(path: Path) -> tuple[np.ndarray, dict]:
    with Image.open(path) as image:
        if image.format not in {"JPEG", "PNG", "MPO"}:
            raise ValueError("Expected JPEG/PNG or the primary JPEG frame of MPO.")
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError("Image exceeds the 12 megapixel limit.")
        # Some phone .jpg files contain an MPO container; evaluate only its primary frame.
        image.seek(0)
        metadata = {"source_width": image.width, "source_height": image.height,
                    "source_format": image.format,
                    "exif_orientation": int(image.getexif().get(274, 1))}
        upright = ImageOps.exif_transpose(image).convert("RGB")
        upright.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
        metadata.update(prepared_width=upright.width, prepared_height=upright.height)
        return cv2.cvtColor(np.asarray(upright), cv2.COLOR_RGB2BGR), metadata


def metrics(rows: list[dict]) -> dict:
    successful = [r for r in rows if r["prediction"] != FAILED]
    return {"images": len(rows), "detected_faces": len(successful),
            "detection_rate": len(successful) / len(rows) if rows else None,
            **score_rows(rows), "classification_given_detection": score_rows(successful),
            "predicted_counts": dict(Counter(r["prediction"] for r in rows))}


def prepare_dataset(root: Path, manifest: list[dict]) -> tuple[list[dict], dict]:
    detector = FaceDetector()
    prepared, faces = [], {}
    for row in manifest:
        if row["duplicate_of"]:
            continue
        current = {**row, "source_width": "", "source_height": "", "source_format": "", "exif_orientation": "",
                   "prepared_width": "", "prepared_height": "", "face_box": "", "error": ""}
        try:
            image, metadata = prepare_photo(root / row["file"])
            current.update(metadata)
            face, box = detector.crop(image)
            current["face_box"] = json.dumps(box)
            faces[row["file"]] = face
        except (ValueError, OSError, cv2.error) as exc:
            current["error"] = str(exc)
        prepared.append(current)
    return prepared, faces


def evaluate_real_photos(root: Path, output: Path, *, lbp_model: Path = DEFAULT_MODEL_PATH,
                         hog_model: Path = BASELINE_MODEL_PATH) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite results: {output}")
    manifest = inventory(root)
    models = {"lbp": lbp_model, "hog": hog_model}
    for path in models.values():
        if not path.is_file():
            raise ValueError(f"Model not found: {path}")
    protocol = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_dir": str(root.resolve()), "input_images": len(manifest),
        "duplicate_policy": "Keep first sorted file per SHA256; record exclusions.",
        "input_policy": "Pillow primary frame (including phone MPO .jpg), EXIF transpose, RGB, longest edge <=1920, LANCZOS; no JPEG re-encoding.",
        "roi_policy": "Haar exactly one face, shared 128x128 ROI; no fallback or manual crop.",
        "label_policy": "Emotion from filename; condition from folder; not independently verified.",
        "fitting": False, "parameter_selection": False, "production_model_changed": False,
        "models": {key: {"path": str(path.resolve()), "sha256": file_hash(path)}
                   for key, path in models.items()},
        "environment": {"python": platform.python_version(), **{
            p: version(p) for p in ("numpy", "Pillow", "opencv-python-headless", "scikit-learn")}},
        "source_sha256": {str(p): file_hash(p) for p in (
            Path(__file__), Path("src/pipeline.py"), Path("src/preprocessing/face_crop.py"),
            Path("src/experiment_utils.py"), Path("src/feature_extraction/lbp_descriptor.py"),
            Path("src/feature_extraction/hog_descriptor.py"),
            Path("src/preprocessing/gamma_correction.py"), Path("src/preprocessing/dog_filter.py"),
            Path("src/preprocessing/contrast_equalization.py"),
            Path("src/emotion_recognition/svm_fer_classifier.py"))},
    }
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "protocol.json", protocol)
    write_csv(output / "manifest.csv", manifest, list(manifest[0]))
    prepared, faces = prepare_dataset(root, manifest)
    write_csv(output / "preparation.csv", prepared, list(prepared[0]))
    results = {}
    for feature_type, path in models.items():
        classifier = load_classifier(path, feature_type=feature_type)
        predictions = []
        for row in prepared:
            prediction = FAILED
            if not row["error"]:
                prediction = predict_emotion(classifier, extract_features(
                    faces[row["file"]], feature_type=feature_type))
            predictions.append({**row, "prediction": prediction})
        write_csv(output / f"predictions_{feature_type}.csv", predictions, list(predictions[0]))
        truth, predicted = [r["true_label"] for r in predictions], [r["prediction"] for r in predictions]
        matrix = confusion_matrix(truth, predicted, labels=[*EMOTIONS, FAILED])[:len(EMOTIONS)]
        write_csv(output / f"confusion_{feature_type}.csv", [
            {"true_label": label, **dict(zip([*EMOTIONS, FAILED], map(int, values)))}
            for label, values in zip(EMOTIONS, matrix)], ["true_label", *EMOTIONS, FAILED])
        results[feature_type] = {
            "overall": metrics(predictions),
            "by_condition": {c: metrics([r for r in predictions if r["condition"] == c])
                             for c in CONDITIONS},
            "by_subject": {s: metrics([r for r in predictions if r["subject"] == s])
                           for s in sorted({r["subject"] for r in predictions})},
            "per_class": classification_report(truth, predicted, labels=list(EMOTIONS),
                                                output_dict=True, zero_division=0),
        }
        print(f"{feature_type}: {json.dumps(results[feature_type]['overall'])}", flush=True)
        del classifier
        gc.collect()
    summary = {"protocol": "protocol.json", "input_images": len(manifest),
               "unique_images": len(prepared), "duplicates_excluded": len(manifest) - len(prepared),
               "results": results}
    save_json(output / "summary.json", summary)
    lines = ["# Bổ sung ảnh thật cho nghiên cứu FER", "",
             "Đánh giá hai model đóng băng; không train, không chọn tham số và không thay E2 cũ.", "",
             f"Đầu vào: {len(manifest)} ảnh; đánh giá {len(prepared)} ảnh unique; "
             f"loại {len(manifest) - len(prepared)} bản trùng SHA-256.", "",
             "| Model | Điều kiện | N | Tìm thấy đúng một mặt | Accuracy toàn hệ thống | Macro F1 (7 lớp) |",
             "|---|---|---:|---:|---:|---:|"]
    for kind, result in results.items():
        for condition, measured in {"all": result["overall"], **result["by_condition"]}.items():
            def percent(value):
                return "N/A" if value is None else f"{value:.2%}"
            lines.append(f"| {kind} | {condition} | {measured['images']} | "
                         f"{percent(measured['detection_rate'])} | {percent(measured['accuracy'])} | "
                         f"{percent(measured['macro_f1'])} |")
    lines += ["", "## Giao thức và giới hạn", "",
              "- EXIF được áp dụng trước detector; ảnh gốc không bị sửa. Không dùng toàn ảnh khi Haar thất bại.",
              "- Hai model dùng cùng ROI; lỗi xử lý tính sai/false negative trong chỉ số toàn hệ thống.",
              "- JSON báo thêm kết quả có điều kiện trên các ảnh tìm được mặt; không đánh đồng với toàn hệ thống.",
              "- Điều kiện sáng và nhãn biểu cảm lấy từ folder/tên file, chưa xác minh độc lập.",
              "- Chỉ vài người, một bộ thu thập nhỏ; điều kiện còn có thể khác pose, thiết bị, biểu cảm.",
              "- Không suy ra quan hệ nhân quả ánh sáng hoặc khả năng tổng quát cho mọi người.",
              "- Macro F1 luôn tính đủ 7 lớp; xem support khi tập con thiếu lớp.",
              "- Xem manifest.csv cho bản trùng/chuẩn hóa subject; preparation.csv cho lỗi và tọa độ mặt.",
              "- Không xuất bản sao ảnh cá nhân vào thư mục báo cáo; không tự gán đây là test chưa từng quan sát.",
              "- Source/model hash và môi trường nằm trong protocol.json; không so trực tiếp với E2 validation FER2013."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/real_photos"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("experiments/results") / datetime.now().strftime(
        "%Y%m%d_%H%M%S_real_photos")
    evaluate_real_photos(args.data_dir, output)
    print(f"Report: {output / 'REPORT.md'}")


if __name__ == "__main__":
    main()
