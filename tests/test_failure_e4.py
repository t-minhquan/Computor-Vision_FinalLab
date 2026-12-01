import csv
import json

import cv2
import numpy as np
import pytest
from sklearn.svm import SVC

from src.emotion_recognition.svm_fer_classifier import save_classifier
from src.experiment_utils import file_hash, read_face
from src.experiments.exp_04_failure import conditions, degrade, run_e4, select_test
from src.pipeline import extract_features


def test_mean_caps_are_monotonic_quantized_and_never_brighten():
    face = np.tile(np.arange(128, dtype=np.uint8) * 2, (128, 1))
    original = face.copy()
    previous = face
    for cap in (20, 15, 10, 5, 2, 0):
        result = degrade(face, {"family": "mean_cap", "value": cap})
        assert result.dtype == np.uint8
        assert np.all(result <= previous)
        assert cap - 1 < result.mean() <= cap if cap else result.max() == 0
        previous = result
    assert np.array_equal(face, original)
    dark = np.full((128, 128), 3, dtype=np.uint8)
    assert np.array_equal(degrade(dark, {"family": "mean_cap", "value": 20}), dark)
    assert not degrade(np.zeros_like(face), {"family": "mean_cap", "value": 20}).any()
    with pytest.raises(ValueError):
        degrade(face, {"family": "mean_cap", "value": -1})


def test_shadow_geometry_and_black_conditions_are_identical():
    face = np.full((128, 128), 180, dtype=np.uint8)
    result = degrade(face, {"family": "left_shadow", "value": 0.25})
    assert np.all(result[:, :32] == 0)
    assert np.all(result[:, 32:] == 180)
    assert np.all(face == 180)
    assert np.array_equal(
        degrade(face, {"family": "mean_cap", "value": 0}),
        degrade(face, {"family": "left_shadow", "value": 1}),
    )
    assert len(conditions()) == 12
    with pytest.raises(ValueError):
        degrade(face, {"family": "left_shadow", "value": 1.01})
    with pytest.raises(ValueError):
        degrade(face, {"family": "unknown", "value": 1})
    with pytest.raises(ValueError):
        degrade(face[:48, :48], {"family": "original", "value": None})


@pytest.fixture
def e4_inputs(tmp_path):
    root = tmp_path / "test"
    rng = np.random.default_rng(5)
    faces, labels = [], []
    aliases = {"angry": "anger", "happy": "happiness", "sad": "sadness"}
    for folder in ("neutral", "happy", "sad", "surprise", "angry", "disgust", "fear"):
        directory = root / folder
        directory.mkdir(parents=True)
        for index in range(5):
            image = rng.integers(0, 256, (48, 48), dtype=np.uint8)
            path = directory / f"{index}.png"
            assert cv2.imwrite(str(path), image)
            faces.append(read_face(root, path.relative_to(root).as_posix()))
            labels.append(aliases.get(folder, folder))
    models = {}
    for kind in ("hog", "lbp"):
        model = SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced")
        model.fit(np.stack([extract_features(face, feature_type=kind) for face in faces]), labels)
        models[kind] = tmp_path / f"{kind}.joblib"
        save_classifier(model, models[kind], feature_type=kind)
    return root, models


def test_test_subset_is_frozen_stratified_and_rejects_training(tmp_path, e4_inputs):
    root, _ = e4_inputs
    rows, total = select_test(root, 14)
    assert total == 35 and len(rows) == 14
    assert rows == select_test(root, 14)[0]
    assert len({r["true_label"] for r in rows}) == 7
    assert all(file_hash(root / r["file"]) == r["sha256"] for r in rows)
    training = tmp_path / "train"
    training.mkdir()
    with pytest.raises(ValueError, match="held-out"):
        select_test(training, 14)
    with pytest.raises(ValueError):
        select_test(root, -1)


def test_e4_uses_frozen_models_and_resumes_without_inference(tmp_path, e4_inputs, monkeypatch):
    root, models = e4_inputs
    hashes = {k: file_hash(v) for k, v in models.items()}
    output = tmp_path / "e4"

    def forbid_fit(*args, **kwargs):
        raise AssertionError("E4 must never fit or modify a model")

    monkeypatch.setattr(SVC, "fit", forbid_fit)
    summary = run_e4(root, models, output, max_samples=14)
    assert summary["images"] == 14 and summary["subset_study"] is True
    assert summary["models_retrained"] is False
    assert len(summary["results"]) == 24
    assert {k: file_hash(v) for k, v in models.items()} == hashes
    for kind in ("hog", "lbp"):
        levels = {r["condition"]: r for r in summary["results"] if r["model"] == kind}
        assert levels["mean_0"]["all_black_images"] == 14
        assert levels["mean_0"]["unique_predictions"] == 1
        assert levels["mean_0"]["accuracy"] == levels["shadow_100"]["accuracy"]
        for level in levels.values():
            assert level["images"] == 14
            assert level["delta_macro_f1_pp"] == pytest.approx(
                100 * (level["macro_f1"] - levels["original"]["macro_f1"])
            )
        with (output / f"predictions_{kind}_mean_0.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        support = sum(r["true_label"] == rows[0]["prediction"] for r in rows)
        assert levels["mean_0"]["accuracy"] == support / len(rows)
    assert (output / "REPORT.md").is_file()
    cases = json.loads((output / "failure_cases.json").read_text())["cases"]
    assert all(
        (case["model"], case["condition"])
        in {("hog", "mean_20"), ("hog", "shadow_50"), ("lbp", "shadow_25")}
        for case in cases
    )
    assert (output / "failure_curves.png").read_bytes().startswith(b"\x89PNG")

    def forbid_load(*args, **kwargs):
        raise AssertionError("Completed levels should not load or predict again")

    monkeypatch.setattr("src.experiments.exp_04_failure.load_classifier", forbid_load)
    resumed = run_e4(root, models, output, max_samples=14, resume=True)
    assert resumed["results"] == summary["results"]
    with pytest.raises(FileExistsError):
        run_e4(root, models, output, max_samples=14)
    (output / "predictions_hog_original.csv").write_text("tampered")
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        run_e4(root, models, output, max_samples=14, resume=True)
    protocol = json.loads((output / "protocol.json").read_text())
    protocol["seed"] = -1
    (output / "protocol.json").write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="protocol mismatch"):
        run_e4(root, models, output, max_samples=14, resume=True)
