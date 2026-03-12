from datetime import datetime

from core.frame_buffer import FrameBuffer
from core.gemini_analyzer import GeminiAnalyzer


class QueryHandler:
    def __init__(self, frame_buffer: FrameBuffer, gemini_analyzer: GeminiAnalyzer):
        self.frame_buffer = frame_buffer
        self.gemini_analyzer = gemini_analyzer

    def handle_query(self, question: str) -> tuple[str, datetime | None]:
        recent = self.frame_buffer.get_recent(3)
        if not recent:
            return "No frames available yet. Camera may still be starting up.", None

        timestamps = [ts for ts, _ in recent]
        frames = [frame for _, frame in recent]
        answer = self.gemini_analyzer.answer_question(frames, question)
        return answer, max(timestamps)
