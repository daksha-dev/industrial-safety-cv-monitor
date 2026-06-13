"""
Pydantic schemas for the Industrial Safety CV Monitor.
Defines all request/response models and data structures.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional, Tuple
from uuid import uuid4

from pydantic import BaseModel, Field


class SeverityLevel(str, Enum):
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ViolationType(str, Enum):
    PERSON_DETECTED = "PERSON_DETECTED"
    PERSON_NEAR_VEHICLE = "PERSON_NEAR_VEHICLE"
    RESTRICTED_ZONE_BREACH = "RESTRICTED_ZONE_BREACH"


class RiskLevel(str, Enum):
    NONE = "NONE"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class BBox(BaseModel):
    """Bounding box with top-left (x1,y1) and bottom-right (x2,y2)."""
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


class Violation(BaseModel):
    type: ViolationType
    severity: SeverityLevel
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: Optional[BBox] = None
    description: str


class DetectionSummary(BaseModel):
    total_objects: int
    total_violations: int
    risk_level: RiskLevel


class DetectionResponse(BaseModel):
    image_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    violations: List[Violation] = []
    summary: DetectionSummary
    annotated_image_url: Optional[str] = None
    original_image_url: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    service: str


class AlertEntry(BaseModel):
    alert_id: str = Field(default_factory=lambda: uuid4().hex[:8])
    timestamp: str
    image_id: str
    violation_type: ViolationType
    severity: SeverityLevel
    confidence: float
    description: str


class AlertsResponse(BaseModel):
    alerts: List[AlertEntry]
    count: int


class ErrorResponse(BaseModel):
    detail: str
    status_code: int = 400
