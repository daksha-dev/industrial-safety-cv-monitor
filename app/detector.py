"""
YOLOv8-based safety violation detector.
Detects objects in industrial worksite images and applies configurable
safety rules to flag potential violations.

NOTE: This uses the pretrained YOLOv8n COCO model. For production PPE
detection (helmets, vests, gloves), you should fine-tune YOLOv8 on a
custom PPE dataset (e.g. SHWD, Hard Hat dataset, or custom labeled data).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from app.utils import (
    DEFAULT_RESTRICTED_ZONE,
    bbox_distance,
    is_point_in_polygon,
    scale_zone_to_image,
)
from app.schemas import (
    BBox,
    DetectionResponse,
    DetectionSummary,
    RiskLevel,
    SeverityLevel,
    Violation,
    ViolationType,
)

# COCO class IDs relevant to industrial safety
COCO_PERSON = 0
COCO_CAR = 2
COCO_TRUCK = 7
COCO_BUS = 5
COCO_MOTORCYCLE = 3
VEHICLE_CLASSES = {COCO_CAR, COCO_TRUCK, COCO_BUS, COCO_MOTORCYCLE}

# Thresholds
PERSON_CONFIDENCE_THRESHOLD = 0.35
VEHICLE_CONFIDENCE_THRESHOLD = 0.30
PROXIMITY_THRESHOLD_PX = 250  # pixels, person-to-vehicle danger zone


class SafetyDetector:
    """Runs YOLOv8 detection and applies safety violation rules."""

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        restricted_zone: Optional[List[Tuple[float, float]]] = None,
    ) -> None:
        """
        Args:
            model_name: YOLOv8 model variant to use.
            restricted_zone: Normalized (0-1) polygon vertices for the
                             restricted danger zone.
        """
        self.model: YOLO = YOLO(model_name)
        self.restricted_zone: List[Tuple[float, float]] = (
            restricted_zone or DEFAULT_RESTRICTED_ZONE
        )
        # Class names from COCO labels
        self._class_names: Dict[int, str] = self.model.names  # type: ignore[assignment]

    def detect(
        self,
        image_path: Path,
        output_dir: Path,
    ) -> DetectionResponse:
        """
        Run detection on an image and return structured results.

        Args:
            image_path: Path to the input image file.
            output_dir: Directory to save the annotated output image.

        Returns:
            DetectionResponse with violations, summary, and output URLs.
        """
        start_time = time.perf_counter()

        # Read image to get dimensions
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not read image from {image_path}")

        img_height, img_width = img.shape[:2]

        # Run YOLOv8 inference
        results = self.model(image_path, verbose=False)
        result = results[0]  # single image

        # Parse detections
        persons: List[Tuple[float, float, float, float, float]] = []  # (x1,y1,x2,y2,conf)
        vehicles: List[Tuple[float, float, float, float, float]] = []

        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()  # type: ignore[union-attr]
            confs = result.boxes.conf.cpu().numpy()   # type: ignore[union-attr]
            clss = result.boxes.cls.cpu().numpy()     # type: ignore[union-attr]

            for box, conf, cls_id in zip(boxes, confs, clss):
                cls_id_int = int(cls_id)
                x1, y1, x2, y2 = box.tolist()
                if cls_id_int == COCO_PERSON and conf >= PERSON_CONFIDENCE_THRESHOLD:
                    persons.append((x1, y1, x2, y2, float(conf)))
                elif cls_id_int in VEHICLE_CLASSES and conf >= VEHICLE_CONFIDENCE_THRESHOLD:
                    vehicles.append((x1, y1, x2, y2, float(conf)))

        # --- Apply safety rules ---
        violations: List[Violation] = []
        img_id = image_path.stem

        # Scale restricted zone to pixel coordinates
        zone_poly = scale_zone_to_image(self.restricted_zone, img_width, img_height)

        for px1, py1, px2, py2, pconf in persons:
            # RULE 1: Person detected observation
            violations.append(
                Violation(
                    type=ViolationType.PERSON_DETECTED,
                    severity=SeverityLevel.INFO,
                    confidence=round(pconf, 2),
                    bbox=BBox(x1=px1, y1=py1, x2=px2, y2=py2),
                    description=f"Person detected in worksite frame ({pconf:.0%} confidence)",
                )
            )

            person_center = ((px1 + px2) / 2, (py1 + py2) / 2)

            # RULE 2: Person near vehicle
            for vx1, vy1, vx2, vy2, vconf in vehicles:
                dist = bbox_distance(
                    (px1, py1, px2, py2), (vx1, vy1, vx2, vy2)
                )
                if dist < PROXIMITY_THRESHOLD_PX:
                    violations.append(
                        Violation(
                            type=ViolationType.PERSON_NEAR_VEHICLE,
                            severity=SeverityLevel.MEDIUM,
                            confidence=round(pconf, 2),
                            bbox=BBox(x1=px1, y1=py1, x2=px2, y2=py2),
                            description=(
                                f"Person within {dist:.0f}px of vehicle "
                                f"({vconf:.0%} confidence)"
                            ),
                        )
                    )

            # RULE 3: Restricted zone breach
            if is_point_in_polygon(person_center, zone_poly):
                violations.append(
                    Violation(
                        type=ViolationType.RESTRICTED_ZONE_BREACH,
                        severity=SeverityLevel.HIGH,
                        confidence=round(pconf, 2),
                        bbox=BBox(x1=px1, y1=py1, x2=px2, y2=py2),
                        description="Person entered restricted danger zone",
                    )
                )

        # --- Draw annotated image ---
        annotated_img = self._draw_annotations(
            img.copy(), persons, vehicles, zone_poly
        )

        # Save output
        output_dir.mkdir(parents=True, exist_ok=True)
        output_filename = f"{img_id}_annotated.jpg"
        output_path = output_dir / output_filename
        cv2.imwrite(str(output_path), annotated_img)

        # --- Build summary ---
        total_objects = len(persons) + len(vehicles)
        total_violations = len(violations)
        risk_level = self._compute_risk_level(violations)

        elapsed = time.perf_counter() - start_time

        return DetectionResponse(
            image_id=img_id,
            violations=violations,
            summary=DetectionSummary(
                total_objects=total_objects,
                total_violations=total_violations,
                risk_level=risk_level,
            ),
            annotated_image_url=f"/static/outputs/{output_filename}",
            original_image_url=f"/static/uploads/{image_path.name}",
        )

    def _draw_annotations(
        self,
        img: np.ndarray,
        persons: List[Tuple[float, float, float, float, float]],
        vehicles: List[Tuple[float, float, float, float, float]],
        zone_poly: np.ndarray,
    ) -> np.ndarray:
        """Draw bounding boxes, labels, and restricted zone on the image."""
        # Draw restricted zone polygon (red, semi-transparent overlay)
        overlay = img.copy()
        cv2.fillPoly(overlay, [zone_poly], (0, 0, 255))
        cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)
        cv2.polylines(img, [zone_poly], isClosed=True, color=(0, 0, 255), thickness=2)

        # Draw zone label
        zone_center = zone_poly.mean(axis=0).astype(int)
        cv2.putText(
            img, "RESTRICTED ZONE",
            (zone_center[0] - 80, zone_center[1]),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
        )

        # Draw person boxes (green)
        for x1, y1, x2, y2, conf in persons:
            pt1, pt2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(img, pt1, pt2, (0, 255, 0), 2)
            label = f"PERSON {conf:.2f}"
            cv2.putText(img, label, (pt1[0], pt1[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Draw vehicle boxes (blue)
        for x1, y1, x2, y2, conf in vehicles:
            pt1, pt2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(img, pt1, pt2, (255, 0, 0), 2)
            label = f"VEHICLE {conf:.2f}"
            cv2.putText(img, label, (pt1[0], pt1[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        return img

    @staticmethod
    def _compute_risk_level(violations: List[Violation]) -> RiskLevel:
        severities = {v.severity for v in violations}
        if not severities:
            return RiskLevel.NONE
        if SeverityLevel.CRITICAL in severities:
            return RiskLevel.CRITICAL
        if SeverityLevel.HIGH in severities:
            return RiskLevel.HIGH
        if SeverityLevel.MEDIUM in severities:
            return RiskLevel.MEDIUM
        return RiskLevel.LOW
