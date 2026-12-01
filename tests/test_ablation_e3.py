import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import pytest
from sklearn.svm import SVC

from src.experiment_utils import (
    BASE,
    SVM,
    measure_illumination,
    prepare_split,
    read_face,
    save_csv,
    score_rows,
)
from src.experiments.exp_03_ablation import ablation_features, processed_face, read_source, run_e3
from src.feature_extraction.lbp_descriptor import extract_lbp
from src.pipeline import extract_features
from src.preprocessing.contrast_equalization import normalize_contrast
from src.preprocessing.gamma_correction import correct_gamma


def test_ablation_removes_only_the_requested_component():
    face = np.random.default_rng(42).integers(0, 256, (128, 128), dtype=np.uint8)
    assert np.array_equal(ablation_features(face, "full"), extract_features(face))
    assert np.array_equal(ablation_features(face, "no_illumination"), extract_lbp(face))
    assert np.array_equal(
        ablation_features(face, "no_dog"), extract_lbp(normalize_contrast(correct_gamma(face)))
    )
    global_features = ablation_features(face, "global_lbp")
    assert global_features.shape == (59,)
    assert global_features.sum() == pytest.approx(1)
    np.testing.assert_allclose(
        global_features, extract_features(face).reshape(64, 59).sum(axis=0), atol=1e-7
    )
    with pytest.raises(ValueError):
        processed_face(face, "unknown")


@pytest.fixture
def e2_source(tmp_path):
    root = tmp_path / "train"
    rng = np.random.default_rng(12)
    for label in ("neutral", "happy", "sad", "surprise", "angry", "disgust", "fear"):
        folder = root / label
        folder.mkdir(parents=True)
        for index in range(10):
            assert cv2.imwrite(
                str(folder / f"{index}.png"), rng.integers(0, 256, (48, 48), dtype=np.uint8)
            )
    split, _, _ = prepare_split(root, 0)
    train = [i for i, r in enumerate(split) if r["split"] == "train"]
    val = [i for i, r in enumerate(split) if r["split"] == "validation"]
    faces = [read_face(root, r["file"]) for r in split]
    features = np.stack([extract_features(face) for face in faces])
    model = SVC(**SVM).fit(features[train], [split[i]["true_label"] for i in train])
    predictions = model.predict(features[val])
    rows = [
        {
            "file": split[i]["file"],
            "true_label": split[i]["true_label"],
            "prediction": str(pred),
            "tier": measure_illumination(faces[i])["tier"],
        }
        for i, pred in zip(val, predictions)
    ]
    source = tmp_path / "e2"
    source.mkdir()
    protocol = {
        "train_dir": str(root),
        "svm": SVM,
        "split": split,
        "environment": {
            "python": platform.python_version(),
            **{
                p: version(p)
                for p in ("numpy", "scikit-learn", "opencv-python-headless", "matplotlib")
            },
        },
    }
    (source / "protocol.json").write_text(json.dumps(protocol))
    (source / "summary.json").write_text(json.dumps({"subset_study": False}))
    path = source / "predictions_reference.csv"
    save_csv(path, rows)
    (source / "result_reference.json").write_text(
        json.dumps(
            {
                "config": {"name": "reference", "factor": "reference", **BASE},
                "metrics": {
                    "name": "reference",
                    "factor": "reference",
                    "features": 3776,
                    **score_rows(rows),
                    "feature_seconds": 0,
                    "fit_seconds": 0,
                    "predict_seconds": 0,
                },
                "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    )
    return source


def test_e3_trains_new_representations_reuses_full_and_resumes(e2_source, tmp_path, monkeypatch):
    output = tmp_path / "e3"
    summary = run_e3(e2_source, output)
    assert (summary["train_images"], summary["validation_images"]) == (56, 14)
    assert [r["features"] for r in summary["results"]] == [3776, 3776, 3776, 59]
    assert summary["results"][0]["origin"] == "cached_e2_reference"
    assert summary["results"][0]["delta_macro_f1_pp"] == 0
    for row in summary["results"]:
        assert row["delta_accuracy_pp"] == pytest.approx(
            100 * (row["accuracy"] - summary["results"][0]["accuracy"])
        )
    assert summary["subset_study"] is False
    assert summary["test_used"] is False
    assert summary["production_model_changed"] is False
    assert (output / "ablation_intermediates.png").read_bytes().startswith(b"\x89PNG")
    assert (output / "REPORT.md").is_file()
    with pytest.raises(FileExistsError):
        run_e3(e2_source, output)

    def forbid(*args, **kwargs):
        raise AssertionError("Completed ablations must not be trained again")

    monkeypatch.setattr("src.experiments.exp_03_ablation.SVC", forbid)
    (output / "OBSERVATIONS.md").write_text("Manual observations to preserve.")
    resumed = run_e3(e2_source, output, resume=True)
    assert resumed["results"] == summary["results"]
    assert "OBSERVATIONS.md" in (output / "REPORT.md").read_text(encoding="utf-8")
    assert (output / "OBSERVATIONS.md").read_text() == "Manual observations to preserve."
    (output / "predictions_no_dog.csv").write_text("tampered")
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        run_e3(e2_source, output, resume=True)


def test_e3_rejects_changed_images_and_reference_predictions(e2_source):
    predictions = e2_source / "predictions_reference.csv"
    original = predictions.read_bytes()
    predictions.write_bytes(original + b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        read_source(e2_source)
    predictions.write_bytes(original)
    protocol = json.loads((e2_source / "protocol.json").read_text())
    first = protocol["split"][0]
    (Path(protocol["train_dir"]) / first["file"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="content changed"):
        read_source(e2_source)
