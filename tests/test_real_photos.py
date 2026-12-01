import json

import numpy as np
import pytest
from PIL import Image

from src.evaluation import real_photos as module


def photo(path, *, orientation=1, color=100):
    path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    exif[274] = orientation
    Image.new("RGB", (80, 40), (color, 50, 20)).save(path, exif=exif)


def test_inventory_preserves_names_records_duplicates_and_subject_typo(tmp_path):
    first = tmp_path / "backlight/Po2_neutral_1.jpg"
    photo(first)
    duplicate = tmp_path / "even_light/P02_neutral_2.jpg"
    duplicate.parent.mkdir()
    duplicate.write_bytes(first.read_bytes())
    rows = module.inventory(tmp_path)
    assert len(rows) == 2
    assert rows[0]["subject"] == "P02"
    assert rows[0]["source_subject"] == "Po2"
    assert rows[1]["duplicate_of"] == rows[0]["file"]
    assert first.exists()
    duplicate.rename(duplicate.with_name("P02_anger_2.jpg"))
    with pytest.raises(ValueError, match="conflicting labels"):
        module.inventory(tmp_path)


def test_prepare_photo_applies_exif_without_modifying_original(tmp_path):
    path = tmp_path / "rotated.jpg"
    photo(path, orientation=6)
    before = path.read_bytes()
    image, metadata = module.prepare_photo(path)
    assert image.shape == (80, 40, 3)
    assert metadata["source_width"] == 80
    assert metadata["prepared_width"] == 40
    assert metadata["exif_orientation"] == 6
    assert path.read_bytes() == before


def test_prepare_phone_mpo_uses_primary_frame(tmp_path, monkeypatch):
    path = tmp_path / "phone.jpg"
    photo(path)
    opened = Image.open(path)
    opened.format = "MPO"
    monkeypatch.setattr(module.Image, "open", lambda path: opened)
    image, metadata = module.prepare_photo(path)
    assert image.shape == (40, 80, 3)
    assert metadata["source_format"] == "MPO"


def test_real_evaluation_shared_roi_and_errors_remain_in_denominator(tmp_path, monkeypatch):
    root = tmp_path / "photos"
    photo(root / "even_light/P01_happiness_1.jpg")
    photo(root / "side_light/P01_sadness_1.jpg", color=150)
    model = tmp_path / "model.joblib"
    model.write_bytes(b"stub trusted model")
    calls, shared = [], []

    class Detector:
        def crop(self, image):
            calls.append(image)
            if len(calls) == 2:
                raise ValueError("Expected exactly one face; found 0.")
            return np.full((128, 128), 100, dtype=np.uint8), (1, 2, 30, 30)

    def features(face, *, feature_type):
        shared.append(face)
        return np.ones(1)

    monkeypatch.setattr(module, "FaceDetector", Detector)
    monkeypatch.setattr(module, "load_classifier", lambda *a, **k: object())
    monkeypatch.setattr(module, "extract_features", features)
    monkeypatch.setattr(module, "predict_emotion", lambda *a: "happiness")
    output = tmp_path / "results"
    summary = module.evaluate_real_photos(root, output, lbp_model=model, hog_model=model)
    assert len(calls) == 2
    assert shared[0] is shared[1]
    for result in summary["results"].values():
        assert result["overall"]["accuracy"] == 0.5
        assert result["overall"]["detection_rate"] == 0.5
        assert result["overall"]["classification_given_detection"]["accuracy"] == 1
        assert result["by_condition"]["side_light"]["accuracy"] == 0
    assert (output / "REPORT.md").is_file()
    assert "processing_error" in (output / "confusion_lbp.csv").read_text()
    protocol = json.loads((output / "protocol.json").read_text())
    assert protocol["fitting"] is False
    assert protocol["parameter_selection"] is False
    with pytest.raises(FileExistsError):
        module.evaluate_real_photos(root, output, lbp_model=model, hog_model=model)


def test_unknown_filename_rejected_before_creating_results(tmp_path):
    photo(tmp_path / "data/even_light/no_label.jpg")
    output = tmp_path / "results"
    with pytest.raises(ValueError, match="Expected condition"):
        module.evaluate_real_photos(tmp_path / "data", output)
    assert not output.exists()
