import csv
import json

import cv2
import numpy as np
import pytest
from sklearn.svm import SVC

from src.emotion_recognition.svm_fer_classifier import EMOTIONS, save_classifier
from src.experiment_utils import file_hash
from src.experiments import exp_06_synthetic_lighting as module


def test_transform_geometry_rounding_and_original_preserved():
    face = np.full((128, 128), 200, dtype=np.uint8)
    before = face.copy()
    assert np.array_equal(module.transform(face, "original"), face)
    assert module.transform(face, "original") is not face
    assert np.all(module.transform(face, "uniform_dim") == 100)
    side = module.transform(face, "soft_side_light")
    assert np.all(side[:, 0] == 50) and np.all(side[:, -1] == 200)
    assert np.all(np.diff(side.astype(int), axis=1) >= 0)
    assert np.max(np.diff(side.astype(int), axis=1)) <= 2
    back = module.transform(face, "backlight_proxy")
    assert back[0, 0] == 170
    assert back[63, 63] == 70
    assert np.array_equal(back, back[::-1, ::-1])
    assert module.transform(np.ones_like(face), "uniform_dim")[0, 0] == 0
    for condition in module.CONDITIONS:
        value = module.transform(face, condition)
        assert value.shape == face.shape and value.dtype == np.uint8
        assert np.array_equal(value, module.transform(face, condition))
    assert np.array_equal(face, before)
    with pytest.raises(ValueError):
        module.transform(face, "unknown")
    with pytest.raises(ValueError):
        module.transform(face[:48], "original")


@pytest.fixture
def inputs(tmp_path, trained_model):
    root = tmp_path / "test"
    rng = np.random.default_rng(71)
    for label in EMOTIONS:
        folder = root / label
        folder.mkdir(parents=True)
        for i in range(3):
            assert cv2.imwrite(str(folder / f"{i}.png"), rng.integers(0, 256, (48, 48), np.uint8))
    hog = tmp_path / "hog.joblib"
    save_classifier(SVC().fit(rng.random((21, 1764)), list(EMOTIONS) * 3), hog, feature_type="hog")
    return root, {"lbp": trained_model, "hog": hog}


def test_full_run_no_fit_covers_all_pairs_and_resumes_without_model_loading(inputs, tmp_path, monkeypatch):
    root, models = inputs
    hashes = {k: file_hash(v) for k, v in models.items()}

    def forbid(*args, **kwargs):
        raise AssertionError("Frozen evaluation must not fit or redo completed inference")

    monkeypatch.setattr(SVC, "fit", forbid)
    output = tmp_path / "run"
    result = module.run(root, output, chunk_size=8, models=models)
    assert result["images"] == 21 and result["prediction_count"] == 168
    assert len(result["results"]) == 8 and result["models_retrained"] is False
    for measured in result["results"]:
        assert measured["images"] == 21 and measured["failed_images"] == 0
    assert (output / "lighting_examples.png").read_bytes().startswith(b"\x89PNG")
    assert (output / "lighting_metrics.png").is_file()
    assert json.loads((output / "status.json").read_text())["status"] == "complete"
    monkeypatch.setattr(module, "load_classifier", forbid)
    assert module.run(root, output, chunk_size=8, models=models, resume=True) == result
    assert {k: file_hash(v) for k, v in models.items()} == hashes
    with pytest.raises(ValueError, match="protocol mismatch"):
        module.run(root, output, chunk_size=9, models=models, resume=True)
    chunk = next((output / "chunks").rglob("*.csv"))
    chunk.write_text(chunk.read_text() + "tampered")
    with pytest.raises(ValueError, match="modified"):
        module.run(root, output, chunk_size=8, models=models, resume=True)


def test_interruption_orphan_csv_and_chunk_size_do_not_change_aggregate(inputs, tmp_path, monkeypatch):
    root, models = inputs
    monkeypatch.setattr(module, "write_outputs", lambda *args: None)
    first = module.run(root, tmp_path / "first", chunk_size=8, models=models)
    original = module.predict_chunk
    calls = []

    def interrupt(*args):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("Simulated interruption")
        return original(*args)

    monkeypatch.setattr(module, "predict_chunk", interrupt)
    interrupted = tmp_path / "interrupted"
    with pytest.raises(RuntimeError, match="Simulated"):
        module.run(root, interrupted, chunk_size=8, models=models)
    assert json.loads((interrupted / "status.json").read_text())["status"] == "running"
    marker = next((interrupted / "chunks").rglob("*.json"))
    marker.unlink()  # CSV without its commit marker must be recomputed.
    monkeypatch.setattr(module, "predict_chunk", original)
    resumed = module.run(root, interrupted, chunk_size=8, models=models, resume=True)
    assert resumed == first
    other = module.run(root, tmp_path / "other", chunk_size=5, models=models)
    assert other == first
    with pytest.raises(FileExistsError):
        module.run(root, interrupted, models=models)


def test_bad_image_counted_in_every_condition_and_resume_rejects_changed_data(inputs, tmp_path, monkeypatch):
    root, models = inputs
    bad = root / "anger/0.png"
    bad.write_bytes(b"not an image")
    monkeypatch.setattr(module, "write_outputs", lambda *args: None)
    output = tmp_path / "bad"
    summary = module.run(root, output, models=models)
    for result in summary["results"]:
        assert result["images"] == 21 and result["failed_images"] == 1
        assert sum(sum(row) for row in result["confusion_matrix"]) == 21
    with (output / "predictions_lbp_original.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["prediction"] == module.FAILED and rows[0]["error"]
    bad.write_bytes(b"changed")
    with pytest.raises(ValueError, match="protocol mismatch"):
        module.run(root, output, models=models, resume=True)


def test_invalid_chunk_size_does_not_create_results(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        module.run(tmp_path, tmp_path / "output", chunk_size=0)
    assert not (tmp_path / "output").exists()
