"""Tests for the FastAPI endpoints."""

from __future__ import annotations

from io import BytesIO

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    """Fixture that triggers the app lifespan so the detector is loaded."""
    with TestClient(app) as c:
        yield c


def test_health_check(client: TestClient) -> None:
    """Health endpoint returns 200 with correct structure."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "industrial-safety-cv-monitor"


def test_alerts_empty(client: TestClient) -> None:
    """Alerts endpoint returns list even when empty."""
    response = client.get("/alerts")
    assert response.status_code == 200
    data = response.json()
    assert "alerts" in data
    assert "count" in data
    assert isinstance(data["alerts"], list)


def test_detect_no_file(client: TestClient) -> None:
    """POST /detect/image without file returns 422 (FastAPI validation)."""
    response = client.post("/detect/image")
    assert response.status_code == 422


def test_detect_invalid_file_type(client: TestClient) -> None:
    """POST /detect/image with non-image file returns error."""
    response = client.post(
        "/detect/image",
        files={"file": ("test.txt", BytesIO(b"not an image"), "text/plain")},
    )
    assert response.status_code == 400
    data = response.json()
    assert "Unsupported" in data["detail"]


def test_dashboard_served(client: TestClient) -> None:
    """Root endpoint returns HTML."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")


def test_metrics_endpoint(client: TestClient) -> None:
    """Metrics endpoint exposes Prometheus metrics."""
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers.get("content-type", "")
