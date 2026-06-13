"""
Prometheus metrics for the Industrial Safety CV Monitor.
Tracks images processed, violations, latency, and errors.
"""

from prometheus_client import Counter, Histogram, generate_latest, REGISTRY

# Counters
images_processed = Counter(
    "safety_images_processed_total",
    "Total number of images processed by the safety monitor",
)

violations_detected = Counter(
    "safety_violations_detected_total",
    "Total number of safety violations detected",
    ["severity"],
)

api_errors = Counter(
    "safety_api_errors_total",
    "Total number of API errors",
    ["endpoint", "error_type"],
)

# Histograms
inference_latency = Histogram(
    "safety_inference_latency_seconds",
    "Inference latency in seconds",
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
)


def get_metrics() -> bytes:
    """Return the current metrics in Prometheus text format."""
    return generate_latest(REGISTRY)
