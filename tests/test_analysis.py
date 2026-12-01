import base64
from concurrent.futures import ThreadPoolExecutor
from time import sleep

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.svm import SVC

from src.analysis import ImageAnalyzer, stage_images
from src.api.main import create_app
from src.emotion_recognition.svm_fer_classifier import EMOTIONS, load_classifier, save_classifier
from src.pipeline import EmotionPipeline, extract_features, preprocessing_stages
from src.preprocessing.face_crop import MAX_UPLOAD_BYTES, decode_image, prepare_cropped_face


@pytest.fixture
def hog_model(tmp_path):
    rng = np.random.default_rng(31)
    model = SVC().fit(rng.random((21, 1764)), list(EMOTIONS) * 3)
    path = tmp_path / "hog.joblib"
    save_classifier(model, path, feature_type="hog")
    return path


def decode_stage(stage):
    data = base64.b64decode(stage["image"].split(",", 1)[1], validate=True)
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def test_analysis_crops_once_and_both_models_receive_the_same_face(trained_model, hog_model, image_bytes, monkeypatch):
    import src.analysis as module

    monkeypatch.setenv("FER_HOG_MODEL_PATH", str(hog_model))
    app = create_app(trained_model)
    image = decode_image(image_bytes)
    expected = cv2.resize(cv2.cvtColor(image[10:110, 20:120], cv2.COLOR_BGR2GRAY), (128, 128))
    crops, feature_inputs = [], []
    original_extract = extract_features

    def crop(image):
        crops.append(True)
        return expected.copy(), (20, 10, 100, 100)

    def record(face, *, feature_type):
        feature_inputs.append((face.copy(), feature_type))
        return original_extract(face, feature_type=feature_type)

    monkeypatch.setattr(module, "extract_features", record)
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.pipeline.detector, "crop", crop)
        assert app.state.analyzer.hog_classifier is None
        prediction = client.post("/api/v1/predict", files={"file": ("face.png", image_bytes)}).json()
        assert app.state.analyzer.hog_classifier is None
        crops.clear()
        response = client.post("/api/v1/analyze", files={"file": ("face.png", image_bytes)})
        assert response.status_code == 200, response.text
        body = response.json()
        assert len(crops) == 1
        assert [preset for _, preset in feature_inputs] == ["lbp", "hog"]
        for face, _ in feature_inputs:
            np.testing.assert_array_equal(face, expected)
        assert body["main_result"]["emotion"] == prediction["emotion"]
        assert body["baseline_result"]["available"] is True
        assert body["face_box"] == {"x": 20, "y": 10, "width": 100, "height": 100}
        assert [s["id"] for s in body["stages"]] == ["gray", "gamma", "dog", "contrast", "lbp"]
        np.testing.assert_array_equal(decode_stage(body["stages"][0]), expected)
        for stage in body["stages"]:
            assert decode_stage(stage).shape[:2] == (128, 128)


@pytest.mark.parametrize("baseline", ["missing", "wrong_version", "empty"])
def test_missing_or_invalid_hog_does_not_break_main_analysis(tmp_path, trained_model, image_bytes, monkeypatch, baseline):
    path = tmp_path / "missing.joblib"
    if baseline == "wrong_version":
        path = trained_model
    elif baseline == "empty":
        path.touch()
    monkeypatch.setenv("FER_HOG_MODEL_PATH", str(path))
    with TestClient(create_app(trained_model)) as client:
        def forbidden(image):
            raise AssertionError("Cropped mode must skip the detector.")

        monkeypatch.setattr(client.app.state.pipeline.detector, "crop", forbidden)
        response = client.post("/api/v1/analyze?cropped_faces=true", files={"file": ("face.png", image_bytes)})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["main_result"]["emotion"] in EMOTIONS
        assert body["baseline_result"]["available"] is False
        assert body["baseline_result"]["error"]
        assert body["input_mode"] == "cropped_faces"


@pytest.mark.parametrize("preset", ["lbp", "lbp_gamma05", "lbp_raw", "hog"])
def test_display_stages_follow_the_active_preset_without_mutating_input(preset):
    face = np.random.default_rng(32).integers(0, 256, (128, 128), dtype=np.uint8)
    before = face.copy()
    stages = preprocessing_stages(face, feature_type=preset)
    encoded = stage_images(face, preset)
    np.testing.assert_array_equal(face, before)
    np.testing.assert_array_equal(decode_stage(encoded[0]), face)
    for stage in encoded[1:4]:
        assert stage["applied"] == (preset in {"lbp", "lbp_gamma05"})
        if not stage["applied"]:
            assert stage["image"] is None
    assert encoded[4]["applied"] == (preset != "hog")
    if "contrast" in stages:
        np.testing.assert_array_equal(decode_stage(encoded[3]), stages["contrast"])
        assert stages["dog"].dtype == np.float32
        assert stages["dog"].min() < 0 < stages["dog"].max()
    else:
        assert list(stages) == ["gray"]


def test_hog_load_is_cached_thread_safe_and_not_counted_in_model_timings(trained_model, tmp_path, image_bytes, monkeypatch):
    import src.analysis as module

    pipeline = EmotionPipeline(trained_model)
    analyzer = ImageAnalyzer(pipeline, tmp_path / "hog.joblib")
    clock = {"time": 0.0, "loads": 0}
    monkeypatch.setattr(module, "perf_counter", lambda: clock["time"])
    prepare = pipeline.prepare_face

    def prepare_timed(*args, **kwargs):
        clock["time"] += 0.1
        return prepare(*args, **kwargs)

    def load(*args, **kwargs):
        clock["loads"] += 1
        clock["time"] += 30
        return object()

    def features(face, *, feature_type):
        clock["time"] += 0.03 if feature_type == "hog" else 0.02
        return np.zeros(1764 if feature_type == "hog" else 3776)

    def predict(*args):
        clock["time"] += 0.01
        return "neutral"

    monkeypatch.setattr(pipeline, "prepare_face", prepare_timed)
    monkeypatch.setattr(module, "load_classifier", load)
    monkeypatch.setattr(module, "extract_features", features)
    monkeypatch.setattr(module, "predict_emotion", predict)
    body = analyzer.analyze(image_bytes, cropped_faces=True)
    assert body["preparation_ms"] == 100
    assert body["main_result"]["latency_ms"] == 30
    assert body["baseline_result"]["latency_ms"] == 40
    assert body["total_ms"] == 30170
    analyzer.analyze(image_bytes, cropped_faces=True)
    assert clock["loads"] == 1

    analyzer.hog_classifier = None
    clock["loads"] = 0

    def concurrent_load(*args, **kwargs):
        clock["loads"] += 1
        sleep(0.03)
        return object()

    monkeypatch.setattr(module, "load_classifier", concurrent_load)
    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(analyzer.baseline, [prepare_cropped_face(decode_image(image_bytes))] * 3))
    assert clock["loads"] == 1
    assert all(result["available"] for result in results)


def test_analysis_upload_and_face_errors(tmp_path, trained_model, image_bytes, monkeypatch):
    with TestClient(create_app(tmp_path / "missing.joblib")) as client:
        assert client.post("/api/v1/analyze", files={"file": ("face.png", image_bytes)}).status_code == 503
    monkeypatch.setenv("FER_HOG_MODEL_PATH", str(tmp_path / "missing_hog.joblib"))
    with TestClient(create_app(trained_model)) as client:
        assert client.post("/api/v1/analyze").status_code == 422
        for content in (b"", b"broken"):
            assert client.post("/api/v1/analyze", files={"file": ("face.png", content)}).status_code == 422
        assert client.post("/api/v1/analyze", files={"file": ("big.png", b"x" * (MAX_UPLOAD_BYTES + 1))}).status_code == 413
        for count in (0, 2):
            def reject(image):
                raise ValueError(f"Expected exactly one face; found {count}.")

            monkeypatch.setattr(client.app.state.pipeline.detector, "crop", reject)
            response = client.post("/api/v1/analyze", files={"file": ("face.png", image_bytes)})
            assert response.status_code == 422
            assert f"found {count}" in response.json()["detail"]


def test_raw_preset_and_hog_primary_are_not_misrepresented(tmp_path, trained_model, hog_model, image_bytes, monkeypatch):
    raw = tmp_path / "raw.joblib"
    save_classifier(load_classifier(trained_model), raw, feature_type="lbp_raw")
    for path, preset in ((raw, "lbp_raw"), (hog_model, "hog")):
        monkeypatch.setenv("FER_FEATURE_TYPE", preset)
        monkeypatch.setenv("FER_HOG_MODEL_PATH", str(hog_model))
        with TestClient(create_app(path)) as client:
            response = client.post("/api/v1/analyze?cropped_faces=true", files={"file": ("face.png", image_bytes)})
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["feature_type"] == preset
            assert not any(stage["applied"] for stage in body["stages"][1:4])
            if preset == "hog":
                assert body["baseline_result"]["available"] is False
                assert not body["stages"][4]["applied"]
