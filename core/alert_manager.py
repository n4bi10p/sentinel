from collections import Counter
from datetime import datetime

from core.gemini_analyzer import AnalysisResult


class AlertManager:
    def __init__(self, sensitivity: str):
        self.sensitivity = sensitivity.lower()
        self.alert_count = 0
        self.last_alert_time: datetime | None = None
        self.event_counts: Counter[str] = Counter()

    def should_alert(self, result: AnalysisResult) -> bool:
        sev = result.severity
        if self.sensitivity == "low":
            return sev in {"high", "critical"}
        if self.sensitivity == "high":
            return sev in {"low", "medium", "high", "critical"}
        return sev in {"medium", "high", "critical"}

    @staticmethod
    def should_send_clip(result: AnalysisResult) -> bool:
        return result.is_suspicious

    def mark_alert(self, result: AnalysisResult) -> None:
        self.alert_count += 1
        self.last_alert_time = datetime.now()
        self.event_counts[result.event_type] += 1

    def format_alert_message(self, result: AnalysisResult, timestamp: datetime) -> str:
        items = ", ".join(result.detected_items) if result.detected_items else "none"
        return (
            "SENTINEL ALERT\n"
            f"Severity: {result.severity.upper()}\n"
            f"Event: {result.event_type}\n"
            f"Confidence: {result.confidence:.2f}\n"
            f"Time: {timestamp.strftime('%H:%M:%S')}\n\n"
            f"What happened:\n{result.description}\n\n"
            f"Detected: {items}\n"
            f"Action: {result.recommended_action}\n"
            "Snapshot and clip attached."
        )

    def format_status_message(self, result: AnalysisResult) -> str:
        return (
            "SENTINEL Status Analysis\n"
            f"Suspicious: {result.is_suspicious}\n"
            f"Severity: {result.severity}\n"
            f"Event: {result.event_type}\n"
            f"Description: {result.description}"
        )

    def get_stats(self) -> dict:
        return {
            "alerts": self.alert_count,
            "last_alert_time": self.last_alert_time.isoformat() if self.last_alert_time else "never",
            "event_counts": dict(self.event_counts),
        }
