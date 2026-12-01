"""Export saved FER predictions with separate ground truth and Vietnamese labels."""

import argparse
import csv
import hashlib
import io
import json
from datetime import datetime
from pathlib import Path, PurePosixPath, PureWindowsPath

from src.emotion_recognition.svm_fer_classifier import EMOTIONS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = PROJECT_ROOT / "experiments/results/20261125_165436_fer_eval"
LABELS_VI = dict(zip(EMOTIONS, (
    "Bình thường", "Vui vẻ", "Buồn bã", "Ngạc nhiên", "Giận dữ", "Ghê tởm", "Sợ hãi",
)))
SOURCE_COLUMNS = ("file", "true_label", "predicted_label", "correct", "latency_ms", "error")
OUTPUT_COLUMNS = (
    "file", "true_label", "true_label_vi", "predicted_label", "predicted_label_vi",
    "correct", "latency_ms", "error",
)


def export_labels(source_dir: Path, output_dir: Path) -> Path:
    """Validate saved predictions before creating a new, exclusive output directory."""
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite label export: {output_dir}")
    source_csv = source_dir / "predictions.csv"
    source_summary = source_dir / "summary.json"
    payload = source_csv.read_bytes()
    summary_payload = source_summary.read_bytes()
    summary = json.loads(summary_payload.decode("utf-8-sig"))
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
    missing = set(SOURCE_COLUMNS) - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"Missing prediction columns: {', '.join(sorted(missing))}")
    rows, seen = [], set()
    for line, row in enumerate(reader, 2):
        if any(not isinstance(row[key], str) for key in SOURCE_COLUMNS):
            raise ValueError(f"Incomplete prediction row at line {line}")
        path = PurePosixPath(row["file"].replace("\\", "/"))
        if (not row["file"] or path == PurePosixPath(".") or path.is_absolute()
                or ".." in path.parts or PureWindowsPath(row["file"]).drive):
            raise ValueError(f"Image path must be relative to the test directory: {row['file']}")
        key = path.as_posix().casefold()
        if key in seen:
            raise ValueError(f"Duplicate image path: {row['file']}")
        seen.add(key)
        if row["true_label"] not in EMOTIONS:
            raise ValueError(f"Unknown ground-truth label at line {line}: {row['true_label']}")
        prediction = row["predicted_label"]
        if prediction not in EMOTIONS and not (
            prediction in {"", "processing_error"} and row["error"]
        ):
            raise ValueError(f"Unknown predicted label at line {line}: {prediction}")
        if row["correct"] not in {"True", "False"}:
            raise ValueError(f"Invalid correct flag at line {line}: {row['correct']}")
        rows.append({
            **{key: row[key] for key in SOURCE_COLUMNS},
            "true_label_vi": LABELS_VI[row["true_label"]],
            "predicted_label_vi": "" if row["error"] else LABELS_VI[prediction],
        })
    failures = sum(bool(row["error"]) for row in rows)
    if len(rows) != summary.get("total_images") or not rows:
        raise ValueError("Prediction row count does not match the non-empty source summary")
    if failures != summary.get("failed_images"):
        raise ValueError("Processing error count does not match the source summary")
    metadata = {
        "exported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "label_source": "saved_evaluation_predictions",
        "source_csv": str(source_csv.resolve()),
        "source_csv_sha256": hashlib.sha256(payload).hexdigest(),
        "source_summary_path": str(source_summary.resolve()),
        "source_summary_sha256": hashlib.sha256(summary_payload).hexdigest(),
        "source_summary": summary,
        "total_images": len(rows),
        "failed_images": failures,
        "labels_vi": LABELS_VI,
        "note": "Predictions belong to the saved evaluation, not a fresh model run. "
                "Ground truth is separate; do not use predictions as reference labels or training data.",
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "labels.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or PROJECT_ROOT / "experiments/results" / datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f_test_labels"
    )
    try:
        print(export_labels(args.source_dir, output))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
