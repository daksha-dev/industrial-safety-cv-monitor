"""
In-memory alert store for tracking safety violation alerts.
Stores alerts in a list with timestamp and metadata.
"""

from datetime import datetime, timezone
from typing import List

from app.schemas import AlertEntry, SeverityLevel, ViolationType


class AlertStore:
    """Thread-safe in-memory store for detection alerts."""

    def __init__(self) -> None:
        self._alerts: List[AlertEntry] = []

    def add_alert(
        self,
        image_id: str,
        violation_type: ViolationType,
        severity: SeverityLevel,
        confidence: float,
        description: str,
    ) -> AlertEntry:
        entry = AlertEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            image_id=image_id,
            violation_type=violation_type,
            severity=severity,
            confidence=confidence,
            description=description,
        )
        self._alerts.append(entry)
        return entry

    def get_alerts(self, limit: int = 100) -> List[AlertEntry]:
        return self._alerts[-limit:]

    def clear(self) -> None:
        self._alerts.clear()


# Singleton instance used across the app
alert_store = AlertStore()
