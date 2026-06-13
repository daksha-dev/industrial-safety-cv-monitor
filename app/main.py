"""
FastAPI application for the Industrial Safety CV Monitor.
Provides REST endpoints for image upload, detection, alerts, and metrics.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.alert_store import alert_store
from app.detector import SafetyDetector
from app.metrics import (
    api_errors,
    get_metrics,
    images_processed,
    inference_latency,
    violations_detected,
)
from app.schemas import (
    AlertsResponse,
    DetectionResponse,
    HealthResponse,
)
from app.utils import ensure_dir

# ── App setup ──────────────────────────────────────────────────────────

# Project paths
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = STATIC_DIR / "uploads"
OUTPUT_DIR = STATIC_DIR / "outputs"
TEMPLATES_DIR = BASE_DIR / "templates"

# Ensure directories exist
ensure_dir(UPLOAD_DIR)
ensure_dir(OUTPUT_DIR)

# Singleton detector — loaded once at startup
detector: Optional[SafetyDetector] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector
    detector = SafetyDetector()
    yield


app = FastAPI(
    title="Industrial Safety CV Monitor",
    description="AI-powered PPE and safety violation detection for industrial worksites",
    version="1.0.0",
    lifespan=lifespan,
)

# Mount static files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Jinja2 templates
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


# ── Endpoints ──────────────────────────────────────────────────────────


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request) -> HTMLResponse:
    """Serve the main dashboard UI."""
    return templates.TemplateResponse(request, "index.html")


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(status="ok", service="industrial-safety-cv-monitor")


@app.post("/detect/image", response_model=DetectionResponse)
async def detect_image(file: UploadFile = File(...)) -> DetectionResponse:
    """
    Upload an image for safety violation detection.
    Returns structured violation data and annotated image URL.
    """
    if detector is None:
        api_errors.labels(endpoint="/detect/image", error_type="detector_not_loaded").inc()
        raise HTTPException(status_code=500, detail="Detector not initialized")

    # Validate file
    if not file.filename or not file.content_type:
        api_errors.labels(endpoint="/detect/image", error_type="invalid_file").inc()
        raise HTTPException(status_code=400, detail="No file provided")

    allowed_types = {"image/jpeg", "image/png", "image/jpg", "image/webp"}
    if file.content_type not in allowed_types:
        api_errors.labels(endpoint="/detect/image", error_type="invalid_type").inc()
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Use JPEG, PNG, or WebP.",
        )

    # Save uploaded file
    file_ext = Path(file.filename).suffix or ".jpg"
    unique_name = f"{uuid.uuid4().hex}{file_ext}"
    upload_path = UPLOAD_DIR / unique_name
    contents = await file.read()
    upload_path.write_bytes(contents)

    # Run detection
    try:
        with inference_latency.time():
            result = detector.detect(upload_path, OUTPUT_DIR)

        # Track metrics
        images_processed.inc()
        for v in result.violations:
            violations_detected.labels(severity=v.severity.value).inc()

        # Store alerts
        for v in result.violations:
            alert_store.add_alert(
                image_id=result.image_id,
                violation_type=v.type,
                severity=v.severity,
                confidence=v.confidence,
                description=v.description,
            )

        return result

    except Exception as exc:
        api_errors.labels(endpoint="/detect/image", error_type="detection_error").inc()
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(exc)}")


@app.get("/alerts", response_model=AlertsResponse)
async def get_alerts(limit: int = 100) -> AlertsResponse:
    """Return the latest safety alerts."""
    alerts = alert_store.get_alerts(limit)
    return AlertsResponse(alerts=alerts, count=len(alerts))


@app.get("/metrics")
async def metrics() -> PlainTextResponse:
    """Expose Prometheus metrics."""
    return PlainTextResponse(content=get_metrics().decode(), media_type="text/plain")



