import os
from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.analysis import ImageAnalyzer
from src.emotion_recognition.svm_fer_classifier import (
    BASELINE_MODEL_PATH,
    DEFAULT_MODEL_PATH,
    EMOTIONS,
)
from src.hardware import (
    ResourceMeter,
    hardware_report,
    log_hardware,
)
from src.pipeline import EmotionPipeline
from src.preprocessing.face_crop import MAX_UPLOAD_BYTES


class FaceBox(BaseModel):
    x: int
    y: int
    width: int
    height: int


class ResourceUsage(BaseModel):
    compute_device: str
    server_ms: float
    ram_process_mb: float | None = None
    ram_delta_mb: float | None = None
    ram_peak_mb: float | None = None
    vram_process_mb: float | None = None
    vram_shared_mb: float | None = None


class Prediction(BaseModel):
    emotion: str
    face_box: FaceBox
    latency_ms: float
    timings_ms: dict[str, float] | None = None
    resources: ResourceUsage | None = None


class LatencyStats(BaseModel):
    mean_ms: float
    median_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float


class BenchmarkResponse(BaseModel):
    runs: int
    input_mode: str
    emotion: str
    latency: LatencyStats
    stages_mean_ms: dict[str, float]
    throughput_fps: float
    resources: ResourceUsage


class ModelAnalysis(BaseModel):
    feature_type: str
    emotion: str | None = None
    latency_ms: float | None = None
    available: bool = True
    error: str | None = None


class AnalysisStage(BaseModel):
    id: str
    title: str
    description: str
    applied: bool
    image: str | None


class AnalysisResponse(BaseModel):
    face_box: FaceBox
    input_mode: str
    feature_type: str
    preparation_ms: float
    total_ms: float
    main_result: ModelAnalysis
    baseline_result: ModelAnalysis
    stages: list[AnalysisStage]
    resources: ResourceUsage | None = None


def read_upload(file: UploadFile) -> bytes:
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image exceeds the 5 MiB limit.")
    return content


def require_model(request: Request) -> EmotionPipeline:
    pipeline = request.app.state.pipeline
    if not pipeline.ready:
        raise HTTPException(503, "No trained model. Train a model and restart the backend.")
    return pipeline


def latency_stats(values: list[float]) -> dict:
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, max(0, round(0.95 * len(ordered)) - 1))]
    return {"mean_ms": round(mean(values), 3), "median_ms": round(median(values), 3),
            "p95_ms": round(p95, 3), "min_ms": round(ordered[0], 3),
            "max_ms": round(ordered[-1], 3)}


def create_app(model_path: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configured = os.environ.get("FER_MODEL_PATH")
        path = model_path
        if path is None:
            path = Path(configured) if configured else DEFAULT_MODEL_PATH
        if configured and model_path is None and not path.is_file():
            raise RuntimeError("FER_MODEL_PATH does not point to a model file.")
        app.state.pipeline = EmotionPipeline(
            path, feature_type=os.environ.get("FER_FEATURE_TYPE", "lbp")
        )
        app.state.analyzer = ImageAnalyzer(
            app.state.pipeline, Path(os.environ.get("FER_HOG_MODEL_PATH", str(BASELINE_MODEL_PATH)))
        )
        if os.environ.get("FER_LOG_HARDWARE", "1") != "0":
            log_hardware()
        yield

    app = FastAPI(
        title="Facial Emotion Recognition API",
        version="0.1.0",
        lifespan=lifespan,
        # Include a small allowance for multipart headers; image bytes are checked separately.
        max_body_size=MAX_UPLOAD_BYTES + 64 * 1024,
        form_limits={"max_files": 1, "max_fields": 0},
    )
    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        html = (static_dir / "index.html").read_text(encoding="utf-8")
        for asset in ("app.js", "evidence.js", "system.js", "style.css"):
            version = sha256((static_dir / asset).read_bytes()).hexdigest()[:12]
            html = html.replace(f'"/static/{asset}"', f'"/static/{asset}?v={version}"')
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok", "model_ready": request.app.state.pipeline.ready}

    @app.get("/api/v1/emotions")
    def emotions():
        return {"emotions": list(EMOTIONS)}

    @app.post(
        "/api/v1/predict",
        response_model=Prediction,
        responses={
            413: {"description": "Upload too large"},
            422: {"description": "Invalid image or face count"},
            503: {"description": "Model not trained"},
        },
    )
    def predict(request: Request, file: UploadFile, cropped_faces: bool = False):
        pipeline = require_model(request)
        with ResourceMeter() as meter:
            content = read_upload(file)
            try:
                result = pipeline.predict(content, cropped_faces=cropped_faces)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        return {**result, "resources": meter.result()}

    @app.post("/api/v1/analyze", response_model=AnalysisResponse, responses={
        413: {"description": "Upload too large"},
        422: {"description": "Invalid image or face count"},
        503: {"description": "Main model not trained"},
    })
    def analyze(request: Request, file: UploadFile, cropped_faces: bool = False):
        require_model(request)
        with ResourceMeter() as meter:
            content = read_upload(file)
            try:
                result = request.app.state.analyzer.analyze(content, cropped_faces=cropped_faces)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        return {**result, "resources": meter.result()}

    @app.get("/api/v1/system")
    def system():
        """Hardware the pipeline runs on and current RAM/VRAM usage of the server process."""
        return hardware_report()

    @app.post("/api/v1/benchmark", response_model=BenchmarkResponse, responses={
        413: {"description": "Upload too large"},
        422: {"description": "Invalid image or face count"},
        503: {"description": "Model not trained"},
    })
    def benchmark(request: Request, file: UploadFile, cropped_faces: bool = False,
                  runs: int = Query(20, ge=1, le=100)):
        """Run the prediction pipeline `runs` times on one image after one warm-up run."""
        pipeline = require_model(request)
        content = read_upload(file)
        try:
            warmup = pipeline.predict(content, cropped_faces=cropped_faces)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        latencies, stages = [], {}
        with ResourceMeter() as meter:
            start = perf_counter()
            for _ in range(runs):
                result = pipeline.predict(content, cropped_faces=cropped_faces)
                latencies.append(result["latency_ms"])
                for key, value in result["timings_ms"].items():
                    stages.setdefault(key, []).append(value)
            elapsed = perf_counter() - start
        return {
            "runs": runs,
            "input_mode": "cropped_faces" if cropped_faces else "face_detection",
            "emotion": warmup["emotion"],
            "latency": latency_stats(latencies),
            "stages_mean_ms": {key: round(mean(values), 3) for key, values in stages.items()},
            "throughput_fps": round(runs / elapsed, 2) if elapsed > 0 else 0.0,
            "resources": meter.result(),
        }

    return app


app = create_app()
