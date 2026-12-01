"""Explain one static image using the production pipeline and the frozen HOG baseline."""

import base64
import logging
import pickle
from pathlib import Path
from threading import Lock
from time import perf_counter

import cv2
import numpy as np

from src.emotion_recognition.svm_fer_classifier import load_classifier, predict_emotion
from src.feature_extraction.lbp_descriptor import uniform_lbp_map
from src.pipeline import EmotionPipeline, extract_features, preprocessing_stages

logger = logging.getLogger(__name__)


def png_data(image: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Cannot encode analysis image.")
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


def stage_images(face: np.ndarray, feature_type: str) -> list[dict]:
    stages = preprocessing_stages(face, feature_type=feature_type)
    details = [
        ("gray", "Mặt đưa vào model", "Ảnh xám 128 × 128 thực sự được dùng; chế độ ảnh đã cắt dùng toàn ảnh."),
        ("gamma", "Gamma Correction", "Nâng vùng tối và nén dải sáng; có thể làm nhiễu rõ hơn."),
        ("dog", "Difference of Gaussians", "Giữ giá trị có dấu khi tính toán. Riêng ảnh hiển thị: xám là 0, tối là âm, sáng là dương."),
        ("contrast", "Chuẩn hóa tương phản", "Đầu vào của LBP sau chuẩn hóa. Không khôi phục chi tiết đã cháy sáng hoặc bị che."),
        ("lbp", "Bản đồ Uniform LBP", "Màu biểu diễn mã mẫu 0–58, không phải độ tin cậy. Model dùng histogram theo lưới 8 × 8 của bản đồ này."),
    ]
    if feature_type != "hog":
        mapped = uniform_lbp_map(stages.get("contrast", face))
        stages["lbp"] = cv2.applyColorMap(np.round(mapped * (255.0 / 58)).astype(np.uint8), cv2.COLORMAP_TURBO)
    result = []
    for key, title, description in details:
        value = stages.get(key)
        if value is None:
            result.append({"id": key, "title": title, "description": "Bỏ qua bước này trong preset đang dùng.",
                           "applied": False, "image": None})
            continue
        if key == "dog":
            limit = max(float(np.abs(value).max()), 1e-6)
            display = np.clip(127.5 + value * (127.5 / limit), 0, 255).astype(np.uint8)
        else:
            display = np.clip(value, 0, 255).astype(np.uint8)
        result.append({"id": key, "title": title, "description": description,
                       "applied": True, "image": png_data(display)})
    return result


class ImageAnalyzer:
    def __init__(self, pipeline: EmotionPipeline, hog_path: Path):
        self.pipeline = pipeline
        self.hog_path = hog_path
        self.hog_classifier = None
        self.hog_lock = Lock()

    def baseline(self, face: np.ndarray) -> dict:
        if self.pipeline.feature_type == "hog":
            return {"feature_type": "hog", "available": False,
                    "error": "Model chính đang dùng HOG; chưa có model LBP để so sánh."}
        with self.hog_lock:
            if self.hog_classifier is None:
                try:
                    self.hog_classifier = load_classifier(self.hog_path, feature_type="hog")
                except (OSError, ValueError, EOFError, pickle.UnpicklingError, IndexError):
                    logger.warning("Cannot load HOG baseline for analysis", exc_info=True)
                    return {"feature_type": "hog", "available": False,
                            "error": "Không nạp được baseline HOG. Kiểm tra file model và phiên bản đặc trưng."}
        start = perf_counter()
        emotion = predict_emotion(self.hog_classifier, extract_features(face, feature_type="hog"))
        return {"feature_type": "hog", "available": True, "emotion": emotion,
                "latency_ms": round((perf_counter() - start) * 1000, 3)}

    def analyze(self, content: bytes, *, cropped_faces: bool = False) -> dict:
        if not self.pipeline.ready:
            raise RuntimeError("No trained model. Train a model and restart the backend.")
        start = perf_counter()
        face, box = self.pipeline.prepare_face(content, cropped_faces=cropped_faces)
        preparation_ms = (perf_counter() - start) * 1000
        inference_start = perf_counter()
        emotion = predict_emotion(
            self.pipeline.classifier, extract_features(face, feature_type=self.pipeline.feature_type)
        )
        main = {"feature_type": self.pipeline.feature_type, "emotion": emotion,
                "latency_ms": round((perf_counter() - inference_start) * 1000, 3)}
        baseline = self.baseline(face)
        images = stage_images(face, self.pipeline.feature_type)
        return {"face_box": box, "input_mode": "cropped_faces" if cropped_faces else "face_detection",
                "feature_type": self.pipeline.feature_type, "preparation_ms": round(preparation_ms, 3),
                "total_ms": round((perf_counter() - start) * 1000, 3),
                "main_result": main, "baseline_result": baseline, "stages": images}
