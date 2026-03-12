import json
import logging
import re
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from utils.image_utils import frame_to_bytes, resize_frame


SURVEILLANCE_PROMPT = """You are an AI surveillance analyst monitoring a live camera feed. Analyze this image and respond ONLY in valid JSON format.

Evaluate the scene for security/unethical concerns:
- Unauthorized persons, trespassing, intrusion
- Aggressive behavior, fighting, harassment, physical altercations
- Vandalism or intentional property damage
- Unattended suspicious objects/bags
- Fire, smoke, environmental hazards
- Other unusual activity that appears unsafe or unethical

Respond strictly in this JSON format:
{
  \"is_suspicious\": true/false,
  \"severity\": \"none\" | \"low\" | \"medium\" | \"high\" | \"critical\",
  \"event_type\": \"none\" | \"intrusion\" | \"trespass\" | \"violence\" | \"vandalism\" | \"hazard\" | \"suspicious_object\" | \"unknown\",
  \"confidence\": 0.0,
  \"description\": \"Brief factual description of the scene\",
  \"detected_items\": [\"list\", \"of\", \"objects\", \"or\", \"activities\"],
  \"recommended_action\": \"None\" | \"Monitor closely\" | \"Alert user\" | \"Immediate attention required\"
}

Be factual and concise. Avoid false alarms for normal behavior. A calm person is not suspicious."""


@dataclass
class AnalysisResult:
    is_suspicious: bool
    severity: str
    event_type: str
    confidence: float
    description: str
    detected_items: list[str]
    recommended_action: str
    raw_response: str


class GeminiAnalyzer:
    def __init__(
        self,
        api_key: str,
        model_name: str,
        max_requests_per_min: int,
        logger: logging.Logger,
        enabled: bool = True,
    ):
        self.logger = logger
        self.model_name = model_name
        self.max_requests_per_min = max_requests_per_min
        self.enabled = enabled
        self._request_times: deque[float] = deque()
        self._disabled_until = 0.0
        self._last_disabled_log = 0.0

        self._client = None
        self._types = None
        if not self.enabled:
            self.logger.warning("Gemini is disabled via config; running in local-only mode.")
            return

        try:
            from google import genai
            from google.genai import types
        except Exception as exc:  # pylint: disable=broad-except
            self.logger.error("Failed to import google.genai SDK: %s", exc)
            self.enabled = False
            return

        self._client = genai.Client(api_key=api_key)
        self._types = types

    @staticmethod
    def _extract_retry_seconds(err_text: str) -> float:
        match = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", err_text, flags=re.IGNORECASE)
        if not match:
            return 0.0
        try:
            return float(match.group(1))
        except ValueError:
            return 0.0

    @staticmethod
    def _is_quota_error(err_text: str) -> bool:
        lowered = err_text.lower()
        return "429" in lowered or "quota exceeded" in lowered

    def _enforce_rate_limit(self) -> None:
        now = time.time()
        if now < self._disabled_until:
            remaining = self._disabled_until - now
            if now - self._last_disabled_log > 30:
                self.logger.warning("Gemini temporarily disabled for %.0fs due to previous quota/network errors.", remaining)
                self._last_disabled_log = now
            raise RuntimeError(f"Gemini temporarily disabled for {remaining:.1f}s")

        while self._request_times and now - self._request_times[0] > 60:
            self._request_times.popleft()
        if len(self._request_times) >= self.max_requests_per_min:
            sleep_for = 60 - (now - self._request_times[0]) + 0.1
            if sleep_for > 0:
                time.sleep(sleep_for)
        self._request_times.append(time.time())

    @staticmethod
    def _strip_fence(text: str) -> str:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            lines = [line for line in lines if not line.startswith("```")]
            cleaned = "\n".join(lines).strip()
        return cleaned

    @staticmethod
    def _fallback_result(reason: str) -> AnalysisResult:
        return AnalysisResult(
            is_suspicious=False,
            severity="none",
            event_type="none",
            confidence=0.0,
            description=reason,
            detected_items=[],
            recommended_action="Monitor closely",
            raw_response=reason,
        )

    def _parse_result(self, raw_text: str) -> AnalysisResult:
        text = self._strip_fence(raw_text)
        data = json.loads(text)
        return AnalysisResult(
            is_suspicious=bool(data.get("is_suspicious", False)),
            severity=str(data.get("severity", "none")).lower(),
            event_type=str(data.get("event_type", "none")).lower(),
            confidence=float(data.get("confidence", 0.0)),
            description=str(data.get("description", "No description")),
            detected_items=[str(x) for x in data.get("detected_items", [])],
            recommended_action=str(data.get("recommended_action", "Monitor closely")),
            raw_response=raw_text,
        )

    def _gen_content_with_images(self, prompt: str, images: list[bytes]) -> str:
        parts = [prompt]
        for image_bytes in images:
            parts.append(self._types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"))

        response = self._client.models.generate_content(
            model=self.model_name,
            contents=parts,
        )
        return (response.text or "").strip()

    def analyze_frame(self, frame: np.ndarray, context: str = "surveillance") -> AnalysisResult:
        del context
        if not self.enabled or self._client is None or self._types is None:
            return self._fallback_result("Gemini disabled by configuration")
        if time.time() < self._disabled_until:
            return self._fallback_result("Gemini temporarily unavailable due to quota limits")

        small = resize_frame(frame, max_width=1024)
        image_bytes = frame_to_bytes(small, quality=85)

        last_err = None
        for attempt in range(3):
            try:
                self._enforce_rate_limit()
                text = self._gen_content_with_images(SURVEILLANCE_PROMPT, [image_bytes]) or "{}"
                return self._parse_result(text)
            except Exception as exc:  # pylint: disable=broad-except
                last_err = exc
                err_text = str(exc)
                if self._is_quota_error(err_text):
                    retry_s = self._extract_retry_seconds(err_text)
                    self._disabled_until = time.time() + max(retry_s, 1800.0)
                    self.logger.error("Gemini quota exceeded. Disabling API calls for %.0fs.", max(retry_s, 1800.0))
                    break
                if "temporarily disabled" in err_text.lower():
                    break
                backoff = 2**attempt
                self.logger.warning("Gemini analyze failed (attempt %s): %s", attempt + 1, exc)
                time.sleep(backoff)

        self.logger.error("Gemini analyze failed after retries: %s", last_err)
        return self._fallback_result("Gemini analysis unavailable")

    def answer_question(self, frames: list[np.ndarray], question: str) -> str:
        if not frames:
            return "No frames available yet. Camera may still be starting up."
        if not self.enabled or self._client is None or self._types is None:
            return "Gemini is disabled right now. Local camera pipeline is running."
        if time.time() < self._disabled_until:
            return "Gemini is temporarily unavailable due to API quota limits. Try again later."

        prompt = (
            "You are a live surveillance AI assistant. "
            f"You have access to {len(frames)} recent camera frames from a surveillance system.\n\n"
            f'The user is asking: "{question}"\n\n'
            "Answer directly and concisely from visible evidence only. "
            "If uncertain, say what is not visible. Keep the answer under 100 words."
        )

        images = []
        for frame in frames[:3]:
            small = resize_frame(frame, max_width=1024)
            images.append(frame_to_bytes(small, quality=80))

        last_err = None
        for attempt in range(3):
            try:
                self._enforce_rate_limit()
                text = self._gen_content_with_images(prompt, images)
                return text or "I could not determine that from current frames."
            except Exception as exc:  # pylint: disable=broad-except
                last_err = exc
                err_text = str(exc)
                if self._is_quota_error(err_text):
                    retry_s = self._extract_retry_seconds(err_text)
                    self._disabled_until = time.time() + max(retry_s, 1800.0)
                    self.logger.error("Gemini quota exceeded. Disabling Q&A calls for %.0fs.", max(retry_s, 1800.0))
                    break
                if "temporarily disabled" in err_text.lower():
                    break
                self.logger.warning("Gemini Q&A failed (attempt %s): %s", attempt + 1, exc)
                time.sleep(2**attempt)

        return f"I couldn't answer right now because analysis service failed: {last_err}"
