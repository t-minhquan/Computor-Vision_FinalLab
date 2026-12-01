"""Inspect the exact 128x128 inputs, preprocessing and predictions for local images."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.emotion_recognition.svm_fer_classifier import DEFAULT_MODEL_PATH, FEATURE_SPECS
from src.experiment_utils import file_hash, save_json
from src.pipeline import EmotionPipeline, extract_features
from src.preprocessing.contrast_equalization import normalize_contrast
from src.preprocessing.dog_filter import filter_dog
from src.preprocessing.face_crop import MAX_UPLOAD_BYTES, decode_image, prepare_cropped_face
from src.preprocessing.gamma_correction import correct_gamma


def image_stats(image: np.ndarray) -> dict:
    return {"min": float(image.min()), "max": float(image.max()),
            "mean": float(image.mean()), "std": float(image.std()),
            "unique_values": int(np.unique(image).size),
            "pixels_below_40": float(np.mean(image < 40))}


def diagnose(inputs: list[Path], output: Path, *, model: Path = DEFAULT_MODEL_PATH,
             feature_type: str = "lbp") -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite diagnostics: {output}")
    if not inputs or any(not p.is_file() for p in inputs):
        raise ValueError("Provide at least one existing image file.")
    if not model.is_file():
        raise ValueError(f"Model not found: {model}")
    pipeline = EmotionPipeline(model, feature_type=feature_type)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, path in enumerate(inputs):
        with path.open("rb") as stream:
            content = stream.read(MAX_UPLOAD_BYTES + 1)
        try:
            image = decode_image(content)
        except ValueError as exc:
            rows.append({"file": str(path), "error": str(exc)})
            continue
        identity = f"{index:02d}_{hashlib.sha256(content).hexdigest()[:10]}"
        for mode in ("cropped_faces", "face_detection"):
            try:
                if mode == "cropped_faces":
                    face = prepare_cropped_face(image)
                    height, width = image.shape[:2]
                    box = (0, 0, width, height)
                else:
                    face, box = pipeline.detector.crop(image)
            except ValueError as exc:
                rows.append({"file": str(path), "mode": mode, "error": str(exc)})
                continue
            # Reproduce the known E4 left-mask failure on the same aligned face.
            conditions = ("original", "shadow_25") if mode == "cropped_faces" else ("original",)
            for condition in conditions:
                current = face.copy()
                if condition == "shadow_25":
                    current[:, :32] = 0
                features = extract_features(current, feature_type=feature_type)
                prediction = str(pipeline.classifier.predict(features.reshape(1, -1))[0])
                scores = pipeline.classifier.decision_function(features.reshape(1, -1))[0]
                gamma = correct_gamma(current, 0.5 if feature_type == "lbp_gamma05" else 0.2)
                dog = filter_dog(gamma)
                contrast = normalize_contrast(dog)
                before_descriptor = current if feature_type in {"lbp_raw", "hog"} else contrast
                name = f"{identity}_{mode}_{condition}"
                face_path = output / f"{name}_face.png"
                if not cv2.imwrite(str(face_path), current):
                    raise OSError(f"Cannot write {face_path}")
                np.save(output / f"{name}_features.npy", features, allow_pickle=False)
                fig, axes = plt.subplots(1, 5, figsize=(13, 3), layout="constrained")
                for ax, view, title in zip(
                    axes, (current, gamma, dog, contrast, before_descriptor),
                    ("Exact face 128x128", "Gamma", "DoG signed", "Contrast", "Descriptor input"),
                    strict=True,
                ):
                    limit = max(float(np.abs(dog).max()), 1e-6)
                    kwargs = {"cmap": "coolwarm", "vmin": -limit, "vmax": limit} if title == "DoG signed" else {"cmap": "gray", "vmin": 0, "vmax": 255}
                    ax.imshow(view, **kwargs)
                    ax.set_title(title)
                    ax.axis("off")
                fig.suptitle(f"{mode} / {condition} / {feature_type}: {prediction}")
                fig.savefig(output / f"{name}_stages.png", dpi=130)
                plt.close(fig)
                rows.append({
                    "file": str(path), "sha256": hashlib.sha256(content).hexdigest(),
                    "mode": mode, "condition": condition, "prediction": prediction,
                    "source_shape": list(image.shape), "source_aspect_ratio": image.shape[1] / image.shape[0],
                    "face_box": list(box), "face_png": face_path.name,
                    "stages_png": f"{name}_stages.png", "features_npy": f"{name}_features.npy",
                    "face_stats": image_stats(current), "descriptor_input_stats": image_stats(before_descriptor),
                    "feature_stats": {"sum": float(features.sum()), "nonzero": int(np.count_nonzero(features)),
                                      "max": float(features.max()),
                                      "sha256": hashlib.sha256(features.tobytes()).hexdigest()},
                    "decision_scores": dict(zip(pipeline.classifier.classes_.tolist(), scores.tolist(), strict=True)),
                })
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    summary = {"created_at": now, "model": str(model.resolve()), "model_sha256": file_hash(model),
               "feature_type": feature_type, "feature_version": FEATURE_SPECS[feature_type][1],
               "rows": rows, "original_predicted_counts": dict(Counter(
                   r["prediction"] for r in rows if r.get("condition") == "original")),
               "shadow_predicted_counts": dict(Counter(
                   r["prediction"] for r in rows if r.get("condition") == "shadow_25"))}
    save_json(output / "summary.json", summary)
    lines = ["# FER — Input and preprocessing diagnosis", "",
             "- **Motivation/Background**: Investigate repeated sadness predictions.",
             "- **Purpose**: Separate ROI errors from preprocessing/model behavior.",
             "- **Overview Pipeline**: Decode → whole-image or Haar ROI → exact shared features → model.",
             "- **Detailed Plan**: Compare exact faces, stages, feature statistics and the E4 mask probe.",
             "- **References**: [Diagnostics](summary.json), source model hash recorded there.",
             f"- **Created**: {now}", f"- **Last Updated**: {now}", "",
             f"> **5W1H**: What: predictions, not accuracy; Why: diagnose repeated labels; When: {now}; "
             "Where: local CPU and this folder; Who: FER project; How: same loaded model, exact shared "
             "feature extraction, both ROI modes; optional Haar failure is reported, not bypassed.", "",
             "| Image | Mode | Condition | Prediction/error |", "|---|---|---|---|"]
    lines += [f"| {Path(r['file']).name} | {r.get('mode', 'decode')} | {r.get('condition', '—')} | "
              f"{r.get('prediction', r.get('error', ''))} |" for r in rows]
    lines += ["", "The shadow probe blacks out the left 25% of a cropped face; it reproduces an E4 "
              "condition, not a real soft shadow. For raw LBP/HOG the Gamma/DoG/contrast panels are "
              "diagnostic comparisons only; the final Descriptor input panel is the actual input.",
              "", "Decision scores are uncalibrated SVM scores, not probabilities or confidence. "
              "No accuracy is reported without verified ground-truth labels. A repeated label alone "
              "does not identify the cause. These are local file bytes; frontend JPEG re-encoding may "
              "change inputs slightly. To compare FE/BE, inspect the actual API Response as well."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--feature-type", choices=FEATURE_SPECS, default="lbp")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    inputs = []
    for path in args.input:
        inputs.extend(sorted(p for p in path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
                      if path.is_dir() else [path])
    output = args.output_dir or Path("experiments/results") / datetime.now().strftime("%Y%m%d_%H%M%S_diagnosis")
    try:
        diagnose(inputs, output, model=args.model, feature_type=args.feature_type)
        print(json.dumps({"output": str(output)}, indent=2))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
