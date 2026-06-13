# Industrial Safety CV Monitor

**AI-powered PPE and safety violation detection for industrial worksites.**

---

## Problem Statement

Every year, thousands of workplace injuries occur in industrial settings due to missing or improper Personal Protective Equipment (PPE) and safety zone violations. Manual monitoring is expensive, inconsistent, and doesn't scale. This project provides an automated, AI-driven solution that analyzes worksite imagery in real time, detects potential safety violations, and surfaces structured alerts — enabling safety officers to respond before incidents happen.

## Why This Matters

- **OSHA compliance**: Automates detection of common safety violations
- **Scalable monitoring**: One model can monitor feeds from dozens of cameras
- **Reduced incident response time**: Instant alerts instead of periodic manual reviews
- **Objective evidence**: Annotated images provide audit trails for every detection
- **Cost effective**: Runs on commodity hardware; deployable on edge devices (Jetson, Raspberry Pi)

## Features

- Upload worksite images and get instant safety violation analysis
- YOLOv8 object detection for persons, vehicles, and machinery
- Three configurable safety rules:
  - **Person Detected** (INFO) — every person in the frame is noted
  - **Person Near Vehicle** (MEDIUM) — worker proximity to moving vehicles
  - **Restricted Zone Breach** (HIGH) — person inside a defined danger zone
- In-memory alert store with timestamped violation records
- Prometheus metrics (`/metrics`) for monitoring inference latency, error rates, and throughput
- Dark industrial-themed dashboard with drag-and-drop upload
- Dockerized with one-command startup

## Architecture Flow

```
Upload Image → YOLOv8 Detection → Rule Engine → Alert JSON → Annotated Evidence → Dashboard
                     │                   │
                     ▼                   ▼
              [OpenCV Annotate]    [In-Memory Alert Store]
                     │                   │
                     ▼                   ▼
              Saved Output Image   GET /alerts endpoint
                     │
                     ▼
              Prometheus Metrics (/metrics)
```

## Tech Stack

| Layer       | Technology                          |
|-------------|-------------------------------------|
| Backend     | Python 3.11, FastAPI, Uvicorn       |
| Detection   | Ultralytics YOLOv8 (yolov8n.pt)    |
| Vision      | OpenCV, NumPy                       |
| Validation  | Pydantic v2                         |
| Frontend    | Jinja2 Templates, vanilla JS, CSS   |
| Metrics     | prometheus-client                   |
| Testing     | pytest, httpx                       |
| Container   | Docker, docker-compose              |
| CI/CD       | GitHub Actions                      |

## API Endpoints

| Method | Path           | Description                                   |
|--------|----------------|-----------------------------------------------|
| GET    | `/`            | Dashboard UI (HTML)                           |
| GET    | `/health`      | Health check — returns `{"status":"ok"}`      |
| POST   | `/detect/image`| Upload image, run detection, return JSON      |
| GET    | `/alerts`      | List recent safety alerts (in-memory store)   |
| GET    | `/metrics`     | Prometheus metrics endpoint                   |

### POST /detect/image Response Example

```json
{
  "image_id": "a1b2c3d4e5f6",
  "violations": [
    {
      "type": "PERSON_DETECTED",
      "severity": "INFO",
      "confidence": 0.91,
      "bbox": { "x1": 120, "y1": 80, "x2": 300, "y2": 450 },
      "description": "Person detected in worksite frame (91% confidence)"
    },
    {
      "type": "RESTRICTED_ZONE_BREACH",
      "severity": "HIGH",
      "confidence": 0.91,
      "bbox": { "x1": 120, "y1": 80, "x2": 300, "y2": 450 },
      "description": "Person entered restricted danger zone"
    }
  ],
  "summary": {
    "total_objects": 3,
    "total_violations": 2,
    "risk_level": "HIGH"
  },
  "annotated_image_url": "/static/outputs/a1b2c3d4e5f6_annotated.jpg",
  "original_image_url": "/static/uploads/abc123.jpg"
}
```

## Local Setup

### Prerequisites

- Python 3.11+
- pip

### Steps

```bash
# 1. Clone the repository
git clone <repo-url>
cd industrial-safety-cv-monitor

# 2. Create and activate virtual environment
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the server
uvicorn app.main:app --reload

# 5. Open your browser
# http://localhost:8000
```

On first run, YOLOv8 will automatically download `yolov8n.pt` (~6 MB) from the Ultralytics model zoo.

## Docker Setup

```bash
# Build and start
docker compose up --build

# Or run individually
docker build -t industrial-safety-cv-monitor .
docker run -p 8000:8000 industrial-safety-cv-monitor

# Open http://localhost:8000
```

## Testing

```bash
# Run all tests
pytest

# With verbose output
pytest -v

# Run only detector tests
pytest tests/test_detector.py -v
```

Tests cover:
- API health check, alerts, file validation, metrics
- Bounding box distance calculation
- Restricted zone point-in-polygon logic
- Risk level computation from violations

## Limitations

- **No real PPE detection**: The pretrained YOLOv8 COCO model does not detect helmets, vests, or gloves. The current rules use person presence and proximity as proxies. Real PPE detection requires fine-tuning on a custom dataset.
- **Single-image processing**: No video stream or real-time camera feed support yet.
- **In-memory alerts**: Alerts are lost on server restart. For production, add PostgreSQL or Redis.
- **Hardcoded restricted zone**: The danger zone polygon is statically defined. A production system would allow per-camera zone configuration.

## Future Improvements

- **Fine-tune YOLOv8 on PPE dataset**: Train on SHWD (Safety Helmet Wearing Dataset) or custom labeled data to detect helmets, safety vests, gloves, and boots
- **Video stream support**: Add RTSP/WebSocket ingestion for real-time camera feeds
- **Edge deployment**: Optimize for Jetson Nano/Orin or Raspberry Pi with TensorRT/ONNX
- **PostgreSQL alert storage**: Replace in-memory store with persistent database
- **Grafana dashboard**: Build dashboards on top of Prometheus metrics
- **Multi-camera configuration**: Allow per-camera restricted zones and sensitivity settings
- **Notification integration**: Email, Slack, or SMS alerts for critical violations
- **User authentication**: Add OAuth/JWT for multi-tenant deployments

## Interview Talking Points

1. **System design**: Explain the pipeline — image upload → YOLO inference → rule engine → structured JSON. The separation of detection from business rules makes it easy to add new violation types.

2. **Model choice**: Why YOLOv8n (nano) — speed over accuracy for demo purposes. For production, you'd use YOLOv8m/l or a fine-tuned model. Mention the COCO limitation and how you'd address it.

3. **Safety rules**: The rule engine is pluggable. Each rule is independent — you can add "no-glove", "no-helmet", "person-under-load" rules without changing the detector.

4. **Metrics**: Prometheus integration shows operational awareness. Inference latency histograms help identify model performance degradation.

5. **Production readiness**: Docker, CI pipeline, type hints, Pydantic validation, structured error responses — all demonstrate production engineering practices.

6. **Future direction**: Mention fine-tuning, edge deployment, real-time video, and how the architecture supports these upgrades without rewrites.

## Project Structure

```
industrial-safety-cv-monitor/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app & endpoints
│   ├── detector.py           # YOLOv8 detection + safety rules
│   ├── schemas.py            # Pydantic models
│   ├── alert_store.py        # In-memory alert storage
│   ├── metrics.py            # Prometheus metrics
│   ├── utils.py              # Geometric utilities
│   ├── static/
│   │   ├── uploads/          # Original uploaded images
│   │   ├── outputs/          # Annotated output images
│   │   ├── styles.css        # Dashboard styles
│   │   └── app.js            # Frontend logic
│   └── templates/
│       └── index.html        # Dashboard UI
├── tests/
│   ├── __init__.py
│   ├── test_api.py           # API endpoint tests
│   └── test_detector.py      # Detector + utility tests
├── .github/
│   └── workflows/
│       └── ci.yml            # GitHub Actions CI
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .gitignore
└── README.md
```

## License

MIT
