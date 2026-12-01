import csv
import hashlib
import json

import pytest

from src.emotion_recognition.svm_fer_classifier import EMOTIONS
from src.evaluation.export_labels import LABELS_VI, SOURCE_COLUMNS, export_labels


def write_source(folder, rows, columns=SOURCE_COLUMNS):
    folder.mkdir()
    with (folder / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (folder / "summary.json").write_text(json.dumps({
        "total_images": len(rows), "failed_images": sum(bool(row["error"]) for row in rows),
        "model": "models/fer.joblib", "accuracy": 0.5, "macro_f1": 0.4,
    }), encoding="utf-8")


def sample(label="neutral"):
    return {"file": f"{label}/face.jpg", "true_label": label, "predicted_label": label,
            "correct": "True", "latency_ms": "10.123", "error": ""}


def test_export_preserves_values_and_sources_with_vietnamese_and_bom(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    rows = [sample(label) for label in EMOTIONS]
    rows.append({**sample(), "file": "neutral/bad.jpg", "predicted_label": "processing_error",
                 "correct": "False", "latency_ms": "", "error": "Invalid image data."})
    write_source(source, rows)
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    assert export_labels(source, output) == output
    assert (output / "labels.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    with (output / "labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        exported = list(csv.DictReader(stream))
    assert len(exported) == 8
    for old, new in zip(rows, exported):
        assert {key: new[key] for key in SOURCE_COLUMNS} == old
        assert new["true_label_vi"] == LABELS_VI[old["true_label"]]
        assert new["predicted_label_vi"] == ("" if old["error"] else LABELS_VI[old["predicted_label"]])
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["source_csv_sha256"] == hashlib.sha256(before["predictions.csv"]).hexdigest()
    assert metadata["source_summary_sha256"] == hashlib.sha256(before["summary.json"]).hexdigest()
    assert metadata["failed_images"] == 1
    assert metadata["source_summary"]["model"] == "models/fer.joblib"
    assert before == {p.name: p.read_bytes() for p in source.iterdir()}
    with pytest.raises(FileExistsError):
        export_labels(source, output)


@pytest.mark.parametrize("changes", [
    {"predicted_label": "unknown"}, {"true_label": "unknown"},
    {"predicted_label": "processing_error"}, {"correct": "maybe"},
    {"file": "../outside.jpg"}, {"file": "C:\\outside.jpg"}, {"file": ""},
])
def test_bad_rows_fail_before_creating_output(tmp_path, changes):
    source, output = tmp_path / "source", tmp_path / "output"
    write_source(source, [{**sample(), **changes}])
    with pytest.raises(ValueError):
        export_labels(source, output)
    assert not output.exists()


def test_missing_columns_and_duplicate_paths_fail(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    write_source(source, [sample()], columns=SOURCE_COLUMNS[:-1])
    with pytest.raises(ValueError, match="Missing prediction columns"):
        export_labels(source, output)
    with (source / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SOURCE_COLUMNS)
        writer.writeheader()
        writer.writerows([sample(), {**sample(), "file": "Neutral/FACE.jpg"}])
    with pytest.raises(ValueError, match="Duplicate"):
        export_labels(source, output)
    assert not output.exists()


def test_summary_counts_must_match(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    write_source(source, [sample()])
    for summary in [{"total_images": 2, "failed_images": 0},
                    {"total_images": 1, "failed_images": 1}]:
        (source / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        with pytest.raises(ValueError, match="count"):
            export_labels(source, output)
        assert not output.exists()
