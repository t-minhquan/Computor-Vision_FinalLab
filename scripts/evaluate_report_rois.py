"""Score visually positioned face boxes against the frozen real-photo benchmark."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.emotion_recognition.svm_fer_classifier import load_classifier, predict_emotion
from src.evaluation.real_photos import prepare_photo
from src.experiment_utils import file_hash
from src.pipeline import extract_features
from src.preprocessing.face_crop import prepare_cropped_face

RUN = ROOT / "experiments/results/20261202_real_photos_frozen_v2"
EVIDENCE = ROOT / "experiments/results/20261203_real_photos_reviewed_roi"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    protocol = json.loads((RUN / "protocol.json").read_text(encoding="utf-8"))
    boxes = read_rows(EVIDENCE / "reviewed_boxes.csv")
    prepared = read_rows(RUN / "preparation.csv")
    if [(r["file"], r["sha256"]) for r in boxes] != [(r["file"], r["sha256"]) for r in prepared]:
        raise ValueError("Reviewed images must match the original benchmark.")
    faces = []
    for row, box in zip(prepared, boxes):
        path = ROOT / "data/real_photos" / row["file"]
        if file_hash(path) != row["sha256"]:
            raise ValueError(f"Photo changed: {path}")
        frame, _ = prepare_photo(path)
        x, y, w, h = (int(box[k]) for k in ("x", "y", "width", "height"))
        if not (0 <= x < x+w <= frame.shape[1] and 0 <= y < y+h <= frame.shape[0]):
            raise ValueError(f"Invalid box: {path}")
        faces.append(prepare_cropped_face(frame[y:y+h, x:x+w]))
    results = [{k: row[k] for k in ("file", "true_label")} for row in prepared]
    for kind in ("lbp", "hog"):
        spec = protocol["models"][kind]
        path = ROOT / "models" / Path(spec["path"].replace("\\", "/")).name
        if file_hash(path) != spec["sha256"]:
            raise ValueError(f"Model differs from benchmark: {path}")
        model = load_classifier(path, feature_type=kind)
        original = {r["file"]: r["prediction"] for r in read_rows(RUN / f"predictions_{kind}.csv")}
        for row, face in zip(results, faces):
            row[f"haar_{kind}"] = original[row["file"]]
            row[f"reviewed_{kind}"] = predict_emotion(model, extract_features(face, feature_type=kind))
    with (EVIDENCE / "reviewed_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
