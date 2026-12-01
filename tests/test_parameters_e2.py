import json

import cv2
import numpy as np
import pytest

from src.experiment_utils import BASE, prepare_split
from src.experiments.exp_02_parameters import configurations, parameter_features, run_e2
from src.feature_extraction.lbp_descriptor import (
    UNIFORM_LOOKUP,
    extract_lbp,
    uniform_lbp_map,
    uniform_lookup,
)
from src.pipeline import extract_features


def legacy_lbp(image):
    image = image.astype(np.float32)
    yy, xx = np.mgrid[:128, :128].astype(np.float32)
    codes = np.zeros(image.shape, dtype=np.uint8)
    for p in range(8):
        angle = 2 * np.pi * p / 8
        neighbor = cv2.remap(
            image,
            xx + np.float32(np.cos(angle)),
            yy - np.float32(np.sin(angle)),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        codes |= (neighbor >= image).astype(np.uint8) << p
    mapped = UNIFORM_LOOKUP[codes]
    features = np.concatenate(
        [
            np.bincount(mapped[y : y + 16, x : x + 16].ravel(), minlength=59)
            for y in range(0, 128, 16)
            for x in range(0, 128, 16)
        ]
    ).astype(np.float32)
    return features / features.sum()


def test_default_lbp_remains_identical_for_existing_models():
    image = np.random.default_rng(12).integers(0, 256, (128, 128), dtype=np.uint8)
    assert np.array_equal(extract_lbp(image), legacy_lbp(image))
    assert np.array_equal(parameter_features(image, BASE), extract_features(image))


def test_lbp16_uniform_patterns_and_spatial_histogram():
    lookup = uniform_lookup(16)
    assert len(lookup) == 65536
    assert set(lookup) == set(range(243))
    assert np.count_nonzero(lookup == 242) == 65536 - 242
    constant = np.full((128, 128), 100, dtype=np.uint8)
    mapped = uniform_lbp_map(constant, points=16, radius=2)
    assert np.all(mapped == lookup[65535])
    features = extract_lbp(constant, points=16, radius=2).reshape(64, 243)
    assert np.allclose(features[:, lookup[65535]], 1 / 64)
    assert features.sum() == pytest.approx(1)
    with pytest.raises(ValueError):
        extract_lbp(constant, points=12)
    with pytest.raises(ValueError):
        extract_lbp(constant, radius=0)


def test_e2_changes_one_factor_and_never_invalid_dog():
    configs = configurations()
    assert len(configs) == 9
    for config in configs:
        changed = {k for k in BASE if config[k] != BASE[k]}
        assert changed in (set(), {"gamma"}, {"sigma1"}, {"sigma2"}, {"points", "radius"})
        assert config["sigma1"] < config["sigma2"]


@pytest.fixture
def development_data(tmp_path):
    root = tmp_path / "train"
    rng = np.random.default_rng(4)
    for label in ("neutral", "happy", "sad", "surprise", "angry", "disgust", "fear"):
        folder = root / label
        folder.mkdir(parents=True)
        for index in range(10):
            image = rng.integers(0, 256, (48, 48), dtype=np.uint8)
            assert cv2.imwrite(str(folder / f"{index:02}.png"), image)
    return root


def test_split_is_stratified_reproducible_and_removes_duplicates(development_data):
    root = development_data
    (root / "happy/copy.png").write_bytes((root / "happy/00.png").read_bytes())
    (root / "sad/conflict.png").write_bytes((root / "neutral/00.png").read_bytes())
    rows, excluded, unique_count = prepare_split(root, 0)
    assert rows == prepare_split(root, 0)[0]
    assert len(excluded) == 3
    assert {r["reason"] for r in excluded} == {
        "identical_file_duplicate",
        "identical_file_conflicting_labels",
    }
    train = {r["sha256"] for r in rows if r["split"] == "train"}
    val = {r["sha256"] for r in rows if r["split"] == "validation"}
    assert not train & val
    assert len(rows) == 69
    assert unique_count == 69
    with pytest.raises(ValueError):
        prepare_split(root, -1)


def test_e2_runs_saves_and_resumes_completed_configurations(
    tmp_path, development_data, monkeypatch
):
    output = tmp_path / "e2"
    summary = run_e2(development_data, output, max_samples=0)
    assert summary["train_images"] == 56
    assert summary["validation_images"] == 14
    assert len(summary["results"]) == 9
    assert summary["test_used"] is False
    assert summary["production_model_changed"] is False
    assert (output / "intermediate_lbp16_r2.png").read_bytes().startswith(b"\x89PNG")
    assert (output / "REPORT.md").is_file()

    def forbid(*args, **kwargs):
        raise AssertionError("Completed configurations must not be fit/extracted again")

    monkeypatch.setattr("src.experiments.exp_02_parameters.parameter_features", forbid)
    resumed = run_e2(development_data, output, max_samples=0, resume=True)
    assert resumed["results"] == summary["results"]
    with pytest.raises(FileExistsError):
        run_e2(development_data, output, max_samples=0)
    predictions = output / "predictions_reference.csv"
    predictions.write_text(predictions.read_text() + "tampered")
    with pytest.raises(ValueError, match="predictions changed"):
        run_e2(development_data, output, max_samples=0, resume=True)


def test_resume_rejects_changed_inputs(tmp_path, development_data):
    output = tmp_path / "existing"
    output.mkdir()
    (output / "protocol.json").write_text(json.dumps({"version": -1}))
    with pytest.raises(ValueError, match="protocol mismatch"):
        run_e2(development_data, output, max_samples=0, resume=True)
    test_dir = tmp_path / "test"
    test_dir.mkdir()
    with pytest.raises(ValueError, match="never the test"):
        prepare_split(test_dir, 0)


