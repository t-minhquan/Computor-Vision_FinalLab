import csv
import json

import cv2
import numpy as np
import pytest

from src.experiment_utils import assign_tier, image_path, measure_illumination
from src.experiments.exp_01_illumination import read_predictions, run_e1


@pytest.mark.parametrize(
    "std,dark,expected",
    [
        (25, 0.05, "C1"),
        (25.01, 0.05, "C2"),
        (50, 0.25, "C2"),
        (50.01, 0, "C3"),
        (0, 0.2501, "C3"),
        (0, 1, "C3"),
    ],
)
def test_tier_boundaries(std, dark, expected):
    assert assign_tier(std, dark) == expected


def test_illumination_measures_unnormalized_gray_values():
    image = np.full((128, 128), 80, dtype=np.uint8)
    image[:, 64:] = 160
    measured = measure_illumination(image)
    assert measured == {"std_gray": 40.0, "shadow_ratio": 0.0, "mean_gray": 120.0, "tier": "C2"}
    with pytest.raises(ValueError):
        assign_tier(float("nan"), 0)
    with pytest.raises(ValueError):
        measure_illumination(np.zeros((48, 48), dtype=np.uint8))


@pytest.fixture
def e1_inputs(tmp_path):
    data = tmp_path / "test"
    patterns = [
        np.full((128, 128), 100, dtype=np.uint8),
        np.tile(np.array([80] * 64 + [160] * 64, dtype=np.uint8), (128, 1)),
        np.tile(np.array([0] * 64 + [200] * 64, dtype=np.uint8), (128, 1)),
    ]
    labels = ["neutral", "happiness", "sadness"]
    names = ["neutral/low.png", "happy/medium.png", "sad/high.png"]
    for name, image in zip(names, patterns):
        path = data / name
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), image)
    runs = []
    for kind in ("hog", "lbp"):
        run = tmp_path / kind
        run.mkdir()
        predictions = ["neutral"] * 3 if kind == "hog" else labels
        summary = {
            "data_dir": str(data.resolve()),
            "input_mode": "cropped_faces",
            "total_images": 3,
            "failed_images": 0,
            "accuracy": sum(a == b for a, b in zip(labels, predictions)) / 3,
        }
        # Original LBP evaluations predate feature_type metadata.
        if kind == "hog":
            summary["feature_type"] = "hog"
        (run / "summary.json").write_text(json.dumps(summary))
        with (run / "predictions.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["file", "true_label", "predicted_label", "error"]
            )
            writer.writeheader()
            for name, label, prediction in zip(names, labels, predictions):
                writer.writerow(
                    {"file": name, "true_label": label, "predicted_label": prediction, "error": ""}
                )
        runs.append(run)
    return data, *runs


def test_e1_reuses_predictions_and_preserves_support(tmp_path, e1_inputs, monkeypatch):
    def forbid(*args, **kwargs):
        raise AssertionError("E1 must neither fit nor load a model.")

    monkeypatch.setattr("src.pipeline.EmotionPipeline.__init__", forbid)
    output = tmp_path / "results"
    summary = run_e1(*e1_inputs, output)
    assert summary["total_images"] == 3
    assert summary["unassigned_images"] == 0
    assert [m["images"] for m in summary["tiers"]] == [1, 1, 1]
    assert [m["hog_accuracy"] for m in summary["tiers"]] == [1, 0, 0]
    assert [m["lbp_accuracy"] for m in summary["tiers"]] == [1, 1, 1]
    assert summary["tiers"][0]["hog_macro_f1"] == pytest.approx(1 / 7)
    assert summary["hog_accuracy_monotonic_nonincreasing"] is True
    assert summary["causal_illumination_claim_established"] is False
    assert summary["manual_illumination_audit_complete"] is False
    assert any("lacks emotion classes" in warning for warning in summary["warnings"])
    for name in (
        "tier_metrics.png",
        "class_distribution.png",
        "tier_examples.png",
        "failure_examples.png",
    ):
        assert (output / name).read_bytes().startswith(b"\x89PNG")
    assert len(list(csv.DictReader((output / "strata.csv").open()))) == 3
    assert (output / "REPORT.md").is_file()
    with pytest.raises(FileExistsError):
        run_e1(*e1_inputs, output)


def test_e1_records_unreadable_images_and_empty_tiers(tmp_path, e1_inputs):
    data, hog, lbp = e1_inputs
    (data / "happy/medium.png").write_bytes(b"broken")
    output = tmp_path / "results"
    summary = run_e1(data, hog, lbp, output)
    assert summary["total_images"] == 3
    assert summary["unassigned_images"] == 1
    assert summary["tiers"][1]["hog_accuracy"] is None
    assert summary["hog_accuracy_monotonic_nonincreasing"] is None
    rows = list(csv.DictReader((output / "strata.csv").open()))
    assert any(r["tier"] == "unassigned" and r["measurement_error"] for r in rows)


def test_e1_rejects_mismatched_reference_labels_and_duplicate_rows(e1_inputs):
    data, hog, lbp = e1_inputs
    path = lbp / "predictions.csv"
    original = path.read_text()
    path.write_text(original.replace("happy/medium.png,happiness", "happy/medium.png,anger"))
    with pytest.raises(ValueError, match="does not match image folder"):
        read_predictions(lbp, data, "lbp")
    path.write_text(original + original.splitlines()[1] + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        read_predictions(lbp, data, "lbp")


def test_e1_rejects_path_escape_and_dataset_changes(tmp_path, e1_inputs):
    data, hog, lbp = e1_inputs
    with pytest.raises(ValueError, match="escapes"):
        image_path(data, "../secret.png")
    assert cv2.imwrite(str(data / "happy/extra.png"), np.zeros((128, 128), dtype=np.uint8))
    with pytest.raises(ValueError, match="cover the current dataset"):
        run_e1(data, hog, lbp, tmp_path / "results")
