import cv2
from fastapi.testclient import TestClient

from src import hardware
from src.api.main import create_app, latency_stats
from src.emotion_recognition.svm_fer_classifier import EMOTIONS


def test_hardware_report_names_cpu_and_measures_memory():
    report = hardware.hardware_report()
    assert report["compute_device"].startswith("CPU · ")
    assert report["cpu"]["name"] and report["cpu"]["name"] in report["compute_device"]
    assert report["cpu"]["logical_cores"] >= 1
    assert isinstance(report["gpus"], list)
    usage = report["usage"]
    assert usage["ram_process_mb"] > 0
    assert usage["ram_system_total_mb"] >= usage["ram_process_mb"]
    assert "Thiết bị xử lý" in hardware.format_report(report)


def test_resource_meter_reports_time_ram_and_vram():
    with hardware.ResourceMeter() as meter:
        block = bytearray(8 * 1024 * 1024)
    result = meter.result()
    assert len(block)
    assert result["server_ms"] >= 0
    assert result["ram_process_mb"] > 0
    assert set(result) >= {"compute_device", "ram_delta_mb", "ram_peak_mb",
                           "vram_process_mb", "vram_shared_mb"}


def test_latency_stats():
    stats = latency_stats([5.0, 1.0, 3.0, 2.0, 4.0])
    assert stats == {"mean_ms": 3.0, "median_ms": 3.0, "p95_ms": 5.0, "min_ms": 1.0,
                     "max_ms": 5.0}


def test_system_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("FER_LOG_HARDWARE", "0")
    with TestClient(create_app(tmp_path / "missing.joblib")) as client:
        body = client.get("/api/v1/system").json()
        assert body["compute_device"].startswith("CPU")
        assert body["usage"]["ram_process_mb"] > 0


def test_predict_and_benchmark_return_resources(trained_model, image_bytes, monkeypatch):
    monkeypatch.setenv("FER_LOG_HARDWARE", "0")
    app = create_app(trained_model)
    with TestClient(app) as client:
        monkeypatch.setattr(
            app.state.pipeline.detector, "crop",
            lambda image: (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (0, 0, 128, 128)),
        )
        upload = {"file": ("face.png", image_bytes)}
        result = client.post("/api/v1/predict", files=upload).json()
        assert set(result["timings_ms"]) == {"decode_ms", "face_ms", "features_ms", "classify_ms"}
        resources = result["resources"]
        assert resources["compute_device"].startswith("CPU")
        assert resources["server_ms"] >= result["latency_ms"] >= 0
        assert resources["ram_process_mb"] > 0

        response = client.post("/api/v1/benchmark?runs=3", files=upload)
        assert response.status_code == 200, response.text
        bench = response.json()
        assert bench["runs"] == 3 and bench["emotion"] in EMOTIONS
        assert bench["latency"]["min_ms"] <= bench["latency"]["median_ms"] <= bench["latency"]["max_ms"]
        assert bench["throughput_fps"] > 0
        assert set(bench["stages_mean_ms"]) == set(result["timings_ms"])
        assert client.post("/api/v1/benchmark?runs=0", files=upload).status_code == 422
        assert client.post("/api/v1/benchmark?runs=101", files=upload).status_code == 422


def test_benchmark_requires_model(tmp_path, image_bytes, monkeypatch):
    monkeypatch.setenv("FER_LOG_HARDWARE", "0")
    with TestClient(create_app(tmp_path / "missing.joblib")) as client:
        response = client.post("/api/v1/benchmark", files={"file": ("face.png", image_bytes)})
        assert response.status_code == 503
