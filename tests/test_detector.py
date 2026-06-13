"""Tests for the detector and utility functions."""

from __future__ import annotations

import numpy as np

from app.utils import (
    DEFAULT_RESTRICTED_ZONE,
    bbox_distance,
    is_point_in_polygon,
    scale_zone_to_image,
)
from app.schemas import RiskLevel, SeverityLevel, Violation, ViolationType


class TestBBoxDistance:
    def test_zero_distance(self) -> None:
        bbox = (0.0, 0.0, 100.0, 100.0)
        assert bbox_distance(bbox, bbox) == 0.0

    def test_horizontal_distance(self) -> None:
        a = (0.0, 0.0, 100.0, 100.0)
        b = (200.0, 0.0, 300.0, 100.0)
        # centers: (50,50) and (250,50) -> distance = 200
        assert bbox_distance(a, b) == 200.0

    def test_diagonal_distance(self) -> None:
        a = (0.0, 0.0, 100.0, 100.0)
        b = (300.0, 0.0, 400.0, 100.0)
        # centers: (50,50) and (350,50) -> 300
        assert bbox_distance(a, b) == 300.0


class TestRestrictedZone:
    def test_scale_zone_to_image(self) -> None:
        zone = [(0.5, 0.5), (1.0, 1.0)]
        poly = scale_zone_to_image(zone, img_width=800, img_height=600)
        assert isinstance(poly, np.ndarray)
        assert poly.shape == (2, 2)
        assert poly[0][0] == 400  # 0.5 * 800
        assert poly[0][1] == 300  # 0.5 * 600

    def test_point_inside_zone(self) -> None:
        """Bottom-right quadrant should contain (0.7, 0.7)."""
        img_w, img_h = 1000, 1000
        poly = scale_zone_to_image(DEFAULT_RESTRICTED_ZONE, img_w, img_h)
        inside = is_point_in_polygon((700.0, 700.0), poly)
        assert inside is True

    def test_point_outside_zone(self) -> None:
        """Top-left quadrant should NOT be inside the bottom-right zone."""
        img_w, img_h = 1000, 1000
        poly = scale_zone_to_image(DEFAULT_RESTRICTED_ZONE, img_w, img_h)
        inside = is_point_in_polygon((100.0, 100.0), poly)
        assert inside is False


class TestRiskLevelComputation:
    def test_no_violations(self) -> None:
        from app.detector import SafetyDetector
        result = SafetyDetector._compute_risk_level([])
        assert result == RiskLevel.NONE

    def test_info_only(self) -> None:
        from app.detector import SafetyDetector
        violations = [
            Violation(
                type=ViolationType.PERSON_DETECTED,
                severity=SeverityLevel.INFO,
                confidence=0.9,
                description="test",
            )
        ]
        result = SafetyDetector._compute_risk_level(violations)
        assert result == RiskLevel.LOW

    def test_medium_takes_priority(self) -> None:
        from app.detector import SafetyDetector
        violations = [
            Violation(
                type=ViolationType.PERSON_DETECTED,
                severity=SeverityLevel.INFO,
                confidence=0.9,
                description="test",
            ),
            Violation(
                type=ViolationType.PERSON_NEAR_VEHICLE,
                severity=SeverityLevel.MEDIUM,
                confidence=0.85,
                description="test",
            ),
        ]
        result = SafetyDetector._compute_risk_level(violations)
        assert result == RiskLevel.MEDIUM

    def test_high_takes_priority(self) -> None:
        from app.detector import SafetyDetector
        violations = [
            Violation(
                type=ViolationType.PERSON_DETECTED,
                severity=SeverityLevel.INFO,
                confidence=0.9,
                description="test",
            ),
            Violation(
                type=ViolationType.RESTRICTED_ZONE_BREACH,
                severity=SeverityLevel.HIGH,
                confidence=0.92,
                description="test",
            ),
        ]
        result = SafetyDetector._compute_risk_level(violations)
        assert result == RiskLevel.HIGH
