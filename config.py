import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    telegram_bot_token: str
    authorized_chat_ids: list[int]

    gemini_api_key: str
    gemini_model: str
    enable_gemini: bool
    max_gemini_requests_per_min: int

    camera_index: int
    camera_width: int
    camera_height: int
    camera_fps: int

    motion_threshold: int
    motion_min_area: int
    motion_cooldown_seconds: int

    buffer_size: int
    pre_event_seconds: int
    post_event_seconds: int
    snapshot_dir: str
    clip_dir: str

    analysis_interval_seconds: int
    alert_sensitivity: str
    enable_live_preview: bool
    kill_switch_file: str

    enable_retention_cleanup: bool
    retention_days: int

    log_level: str
    log_file: str


def _parse_chat_ids(raw: str) -> list[int]:
    values = [x.strip() for x in raw.split(",") if x.strip()]
    ids: list[int] = []
    for value in values:
        try:
            ids.append(int(value))
        except ValueError as exc:
            raise ValueError(f"Invalid chat id: {value}") from exc
    return ids


def _get_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_config(env_path: str | None = None) -> Config:
    if env_path:
        load_dotenv(env_path)
    else:
        default_path = Path(__file__).resolve().parent / ".env"
        if default_path.exists():
            load_dotenv(default_path)
        else:
            load_dotenv()

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_ids = _parse_chat_ids(os.getenv("AUTHORIZED_CHAT_IDS", ""))
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not token:
        raise ValueError("TELEGRAM_BOT_TOKEN is required")
    if not chat_ids:
        raise ValueError("AUTHORIZED_CHAT_IDS must include at least one chat id")
    enable_gemini = _get_bool("ENABLE_GEMINI", True)

    if enable_gemini and not gemini_key:
        raise ValueError("GEMINI_API_KEY is required")

    return Config(
        telegram_bot_token=token,
        authorized_chat_ids=chat_ids,
        gemini_api_key=gemini_key,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip(),
        enable_gemini=enable_gemini,
        max_gemini_requests_per_min=int(os.getenv("MAX_GEMINI_REQUESTS_PER_MIN", "12")),
        camera_index=int(os.getenv("CAMERA_INDEX", "0")),
        camera_width=int(os.getenv("CAMERA_WIDTH", "1280")),
        camera_height=int(os.getenv("CAMERA_HEIGHT", "720")),
        camera_fps=int(os.getenv("CAMERA_FPS", "15")),
        motion_threshold=int(os.getenv("MOTION_THRESHOLD", "25")),
        motion_min_area=int(os.getenv("MOTION_MIN_AREA", "1200")),
        motion_cooldown_seconds=int(os.getenv("MOTION_COOLDOWN_SECONDS", "8")),
        buffer_size=int(os.getenv("BUFFER_SIZE", "30")),
        pre_event_seconds=int(os.getenv("PRE_EVENT_SECONDS", "5")),
        post_event_seconds=int(os.getenv("POST_EVENT_SECONDS", "15")),
        snapshot_dir=os.getenv("SNAPSHOT_DIR", "./snapshots"),
        clip_dir=os.getenv("CLIP_DIR", "./clips"),
        analysis_interval_seconds=int(os.getenv("ANALYSIS_INTERVAL_SECONDS", "30")),
        alert_sensitivity=os.getenv("ALERT_SENSITIVITY", "medium").strip().lower(),
        enable_live_preview=_get_bool("ENABLE_LIVE_PREVIEW", False),
        kill_switch_file=os.getenv("KILL_SWITCH_FILE", "./sentinel.kill").strip(),
        enable_retention_cleanup=_get_bool("ENABLE_RETENTION_CLEANUP", True),
        retention_days=int(os.getenv("RETENTION_DAYS", "14")),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
        log_file=os.getenv("LOG_FILE", "./logs/sentinel.log").strip(),
    )
