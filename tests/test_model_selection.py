import json

import cv2
import numpy as np
import pytest

from src.emotion_recognition.svm_fer_classifier import EMOTIONS, load_classifier, save_classifier
from src.evaluation.diagnose import diagnose
from src.experiments import exp_05_model_selection as selection
from src.feature_extraction.lbp_descriptor import extract_lbp
from src.pipeline import EmotionPipeline, extract_features
from src.preprocessing.contrast_equalization import normalize_contrast
from src.preprocessing.dog_filter import filter_dog
from src.preprocessing.gamma_correction import correct_gamma


@pytest.mark.parametrize("preset", ["lbp_gamma05", "lbp_raw"])
def test_presets_match_their_defined_preprocessing_and_reject_wrong_artifacts(tmp_path, preset):
    from sklearn.svm import SVC

    rng = np.random.default_rng(12)
    face = rng.integers(0, 256, (128, 128), dtype=np.uint8)
    expected = face if preset == "lbp_raw" else normalize_contrast(filter_dog(correct_gamma(face, 0.5)))
    np.testing.assert_array_equal(extract_features(face, feature_type=preset), extract_lbp(expected))
    classifier = SVC().fit(rng.random((21, 3776)), list(EMOTIONS) * 3)
    path = tmp_path / "new.joblib"
    save_classifier(classifier, path, feature_type=preset)
    assert load_classifier(path, feature_type=preset).n_features_in_ == 3776
    with pytest.raises(ValueError, match="version"):
        load_classifier(path)
    pipeline = EmotionPipeline(path, feature_type=preset)
    _, encoded = cv2.imencode(".png", face)
    assert pipeline.predict(encoded.tobytes(), cropped_faces=True)["emotion"] in EMOTIONS


def synthetic_train(root):
    rng = np.random.default_rng(42)
    for label in EMOTIONS:
        folder = root / label
        folder.mkdir(parents=True)
        for i in range(6):
            face = rng.integers(0, 256, (48, 48), dtype=np.uint8)
            assert cv2.imwrite(str(folder / f"{i}.png"), face)


def test_selection_has_ten_fits_and_filters_candidates_by_both_metrics():
    configs = selection.configurations()
    assert len(configs) == 10
    rows = [{**config, "accuracy": 0.5, "macro_f1": 0.4} for config in configs]
    assert selection.choose_candidate(rows) is None
    rows[-1].update(accuracy=0.9, macro_f1=0.9)  # HOG must stay a control.
    assert selection.choose_candidate(rows) is None
    rows[0].update(accuracy=0.49, macro_f1=0.6)
    assert selection.choose_candidate(rows) is None
    rows[3].update(accuracy=0.5, macro_f1=0.5)
    rows[4].update(accuracy=0.5, macro_f1=0.5)
    assert selection.choose_candidate(rows)["name"] == "lbp_gamma05_C1"


def test_real_small_selection_resume_and_checkpoint_integrity(tmp_path, monkeypatch):
    root = tmp_path / "train"
    synthetic_train(root)
    output = tmp_path / "selection"
    report = selection.run_selection(root, output, max_samples=0)
    assert len(report["results"]) == 10
    assert report["production_model_changed"] is False
    protocol = json.loads((output / "protocol.json").read_text())
    a = {r["sha256"] for r in protocol["split"] if r["split"] == "train"}
    b = {r["sha256"] for r in protocol["split"] if r["split"] == "validation"}
    assert not a & b
    for result in report["results"]:
        assert sum(result["predicted_counts"].values()) == report["validation_images"]
        assert len(result["confusion_matrix"]) == 7

    def forbidden(*args, **kwargs):
        raise AssertionError("Completed fits must not run again.")

    monkeypatch.setattr(selection.SVC, "fit", forbidden)
    resumed = selection.run_selection(root, output, max_samples=0, resume=True)
    assert resumed["results"] == report["results"]
    with pytest.raises(FileExistsError):
        selection.run_selection(root, output)
    with pytest.raises(ValueError, match="protocol mismatch"):
        selection.run_selection(root, output, max_samples=35, resume=True)
    path = output / "predictions_lbp_C1.csv"
    path.write_text(path.read_text() + "tamper")
    with pytest.raises(ValueError, match="checksum"):
        selection.run_selection(root, output, max_samples=0, resume=True)


def test_feature_cache_integrity_and_data_change_block_resume(tmp_path):
    root = tmp_path / "train"
    synthetic_train(root)
    output = tmp_path / "selection"
    selection.run_selection(root, output, max_samples=0)
    protocol = json.loads((output / "protocol.json").read_text())
    path = output / "features_lbp.npy"
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        selection.cached_features(root, protocol["split"], "lbp", output, print)
    sample = root / EMOTIONS[0] / "0.png"
    sample.write_bytes((root / EMOTIONS[0] / "1.png").read_bytes())
    with pytest.raises(ValueError, match="protocol mismatch"):
        selection.run_selection(root, output, max_samples=0, resume=True)


def test_refit_saves_a_new_versioned_model_without_changing_selection(tmp_path, monkeypatch):
    root = tmp_path / "train"
    synthetic_train(root)
    output = tmp_path / "selection"
    # Force an eligible choice only to exercise refit plumbing on synthetic noise, not accuracy.
    monkeypatch.setattr(selection, "choose_candidate", lambda rows: rows[3])
    selection.run_selection(root, output, max_samples=0, refit=True)
    receipt = json.loads((output / "refit.json").read_text())
    assert receipt["feature_type"] == "lbp_gamma05"
    assert receipt["training_images"] == 42
    load_classifier(output / receipt["model"], feature_type=receipt["feature_type"])

    def forbidden(*args, **kwargs):
        raise AssertionError("Completed refit must not run twice.")

    monkeypatch.setattr(selection.SVC, "fit", forbidden)
    selection.run_selection(root, output, max_samples=0, resume=True, refit=True)


def test_diagnostics_export_the_actual_features_and_report_detection_failure(tmp_path, trained_model, image_bytes, monkeypatch):
    source = tmp_path / "input.png"
    source.write_bytes(image_bytes)

    def missing(self, image):
        raise ValueError("Expected exactly one face; found 0.")

    monkeypatch.setattr("src.preprocessing.face_crop.FaceDetector.crop", missing)
    output = tmp_path / "diagnosis"
    result = diagnose([source], output, model=trained_model)
    assert len(result["rows"]) == 3
    original, shadow, failed = result["rows"]
    face = cv2.imread(str(output / original["face_png"]), cv2.IMREAD_GRAYSCALE)
    np.testing.assert_array_equal(np.load(output / original["features_npy"]), extract_features(face))
    shadow_face = cv2.imread(str(output / shadow["face_png"]), cv2.IMREAD_GRAYSCALE)
    assert np.all(shadow_face[:, :32] == 0)
    assert "found 0" in failed["error"]
    assert (output / original["stages_png"]).is_file()
    assert "not accuracy" in (output / "REPORT.md").read_text()
    with pytest.raises(FileExistsError):
        diagnose([source], output, model=trained_model)


def test_selection_rejects_test_data(tmp_path):
    root = tmp_path / "test"
    root.mkdir()
    with pytest.raises(ValueError, match="TRAIN"):
        selection.run_selection(root, tmp_path / "out")


def test_selection_notebook_compiles_without_kernel_training():
    from pathlib import Path

    notebook = json.loads((Path(__file__).resolve().parents[1] / "notebooks/02_select_fer_colab.ipynb").read_text(encoding="utf-8"))
    sources = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, "selection_cell", "exec")
            assert cell["outputs"] == [] and cell["execution_count"] is None
            sources.append(source)
    combined = "\n".join(sources)
    assert "Chọn model" in "".join(notebook["cells"][0]["source"])
    assert '"src.experiments.exp_05_model_selection"' in combined
    assert '"--max-samples", "10000"' in combined
    assert '"--resume"' in combined and "drive.mount" in combined
    assert ".fit(" not in combined


def test_api_uses_the_explicit_feature_preset(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from sklearn.svm import SVC

    from src.api.main import create_app

    rng = np.random.default_rng(51)
    classifier = SVC().fit(rng.random((21, 3776)), list(EMOTIONS) * 3)
    model = tmp_path / "gamma05.joblib"
    save_classifier(classifier, model, feature_type="lbp_gamma05")
    monkeypatch.setenv("FER_FEATURE_TYPE", "lbp_gamma05")
    with TestClient(create_app(model)) as client:
        assert client.get("/health").json()["model_ready"] is True
        assert client.app.state.pipeline.feature_type == "lbp_gamma05"
    monkeypatch.setenv("FER_FEATURE_TYPE", "lbp")
    with pytest.raises(ValueError, match="version"):
        with TestClient(create_app(model)):
            pass
