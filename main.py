import signal
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from config import load_config
from core.alert_manager import AlertManager
from core.camera import Camera
from core.frame_buffer import FrameBuffer
from core.gemini_analyzer import GeminiAnalyzer
from core.motion_detector import MotionDetector
from core.query_handler import QueryHandler
from core.telegram_handler import TelegramHandler
from core.video_recorder import VideoRecorder
from utils.time_utils import format_uptime
from utils.logger import setup_logger


def should_stop_from_kill_file(path: str) -> bool:
    return Path(path).exists()


def cleanup_old_files(base_dir: str, retention_days: int, logger) -> int:
    cutoff = datetime.now() - timedelta(days=retention_days)
    removed = 0
    p = Path(base_dir)
    if not p.exists():
        return 0
    for item in p.iterdir():
        if not item.is_file():
            continue
        mtime = datetime.fromtimestamp(item.stat().st_mtime)
        if mtime < cutoff:
            item.unlink(missing_ok=True)
            removed += 1
    if removed:
        logger.info("Cleanup removed %s files from %s", removed, base_dir)
    return removed


def main() -> None:
    cfg = load_config()
    logger = setup_logger(cfg.log_file, cfg.log_level)

    Path(cfg.snapshot_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.clip_dir).mkdir(parents=True, exist_ok=True)

    camera = Camera(cfg.camera_index, cfg.camera_width, cfg.camera_height, cfg.camera_fps, logger)
    motion_detector = MotionDetector(cfg.motion_threshold, cfg.motion_min_area, cfg.motion_cooldown_seconds)
    frame_buffer = FrameBuffer(cfg.buffer_size, cfg.snapshot_dir)
    gemini = GeminiAnalyzer(
        cfg.gemini_api_key,
        cfg.gemini_model,
        cfg.max_gemini_requests_per_min,
        logger,
        enabled=cfg.enable_gemini,
    )
    alerts = AlertManager(cfg.alert_sensitivity)
    query_handler = QueryHandler(frame_buffer, gemini)
    video_recorder = VideoRecorder(
        clip_dir=cfg.clip_dir,
        fps=cfg.camera_fps,
        pre_event_seconds=cfg.pre_event_seconds,
        post_event_seconds=cfg.post_event_seconds,
    )
    preview_enabled = cfg.enable_live_preview
    preview_broken = False
    if preview_enabled:
        logger.warning("Live preview enabled. Press 'q' in preview window to stop.")
        import cv2

    running = threading.Event()
    running.set()

    start_ts = time.time()
    stats = {
        "frames_analyzed": 0,
        "last_motion": None,
    }

    def on_query(question: str, chat_id: int) -> None:
        answer, ts = query_handler.handle_query(question)
        when = f"\nBased on footage from {ts.strftime('%H:%M:%S')}" if ts else ""
        msg = f"SENTINEL Response\nQ: {question}\n\nA: {answer}{when}"
        telegram.send_message(msg, chat_id=chat_id)

    def on_status(chat_id: int) -> str:
        del chat_id
        latest = frame_buffer.get_latest()
        status_line = "No frame available yet"
        if latest:
            _, frame = latest
            res = gemini.analyze_frame(frame)
            status_line = alerts.format_status_message(res)
        uptime = format_uptime(time.time() - start_ts)
        return (
            "SENTINEL Status\n"
            "System: Online\n"
            f"Uptime: {uptime}\n"
            f"Frames analyzed: {stats['frames_analyzed']}\n"
            f"Alerts sent: {alerts.alert_count}\n"
            f"Last motion: {stats['last_motion'] or 'N/A'}\n\n"
            f"{status_line}"
        )

    def on_snapshot(chat_id: int) -> str | None:
        del chat_id
        latest = frame_buffer.get_latest()
        if not latest:
            return None
        _, frame = latest
        return frame_buffer.save_snapshot(frame, label="snapshot")

    def on_stats(chat_id: int) -> str:
        del chat_id
        uptime = format_uptime(time.time() - start_ts)
        event_stats = alerts.get_stats().get("event_counts", {})
        return (
            "SENTINEL Stats\n"
            f"Uptime: {uptime}\n"
            f"Frames analyzed: {stats['frames_analyzed']}\n"
            f"Alerts sent: {alerts.alert_count}\n"
            f"Events: {event_stats}"
        )

    def on_stop(chat_id: int) -> str:
        del chat_id
        running.clear()
        return "SENTINEL stopping..."

    telegram = TelegramHandler(cfg.telegram_bot_token, cfg.authorized_chat_ids, logger)
    telegram.register_commands(
        query_callback=on_query,
        status_callback=on_status,
        snapshot_callback=on_snapshot,
        stats_callback=on_stats,
        stop_callback=on_stop,
    )

    def _signal_handler(signum, frame):
        del signum, frame
        running.clear()

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    camera.warmup()
    telegram.start_polling()
    telegram.send_message("SENTINEL is now online and watching.")

    last_analysis_time = 0.0
    last_cleanup_day = datetime.now().date()

    try:
        while running.is_set():
            if should_stop_from_kill_file(cfg.kill_switch_file):
                logger.warning("Kill switch file detected at %s. Shutting down.", cfg.kill_switch_file)
                try:
                    Path(cfg.kill_switch_file).unlink(missing_ok=True)
                except OSError:
                    pass
                running.clear()
                break

            ok, frame = camera.read_frame()
            if not ok or frame is None:
                if camera.needs_reinit():
                    camera.reinitialize()
                time.sleep(0.05)
                continue

            now_dt = datetime.now()
            frame_buffer.add_frame(frame)
            clip_result = video_recorder.ingest_frame(frame, now_dt)
            if clip_result:
                telegram.send_clip(clip_result.clip_path, caption="Event evidence clip")

            motion_detected, _regions = motion_detector.detect(frame)
            if motion_detected:
                stats["last_motion"] = now_dt.strftime("%H:%M:%S")

            now = time.time()
            periodic_due = now - last_analysis_time >= cfg.analysis_interval_seconds
            if motion_detected or periodic_due:
                result = gemini.analyze_frame(frame)
                stats["frames_analyzed"] += 1

                if alerts.should_alert(result):
                    alerts.mark_alert(result)
                    event_label = result.event_type or result.severity
                    video_recorder.start_or_extend_event(event_label, now_dt)
                    snapshot_path = frame_buffer.save_snapshot(frame, label=result.severity)
                    message = alerts.format_alert_message(result, now_dt)
                    telegram.send_alert_bundle(message, image_path=snapshot_path)

                last_analysis_time = now

            if cfg.enable_retention_cleanup and datetime.now().date() != last_cleanup_day:
                cleanup_old_files(cfg.snapshot_dir, cfg.retention_days, logger)
                cleanup_old_files(cfg.clip_dir, cfg.retention_days, logger)
                last_cleanup_day = datetime.now().date()

            if preview_enabled and not preview_broken:
                try:
                    import cv2

                    cv2.imshow("SENTINEL Live Preview", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        logger.info("Live preview requested stop via 'q' key.")
                        running.clear()
                except Exception as exc:  # pylint: disable=broad-except
                    preview_broken = True
                    logger.warning(
                        "Live preview disabled due to OpenCV GUI error: %s. "
                        "Install GUI OpenCV for preview: pip uninstall -y opencv-python-headless && pip install opencv-python",
                        exc,
                    )

            time.sleep(0.1)
    finally:
        final_clip = video_recorder.force_finalize()
        if final_clip:
            telegram.send_clip(final_clip.clip_path, caption="Finalized event clip before shutdown")
        telegram.send_message("SENTINEL is going offline.")
        telegram.stop_polling()
        camera.release()
        if preview_enabled:
            try:
                import cv2

                cv2.destroyAllWindows()
            except Exception:
                pass


if __name__ == "__main__":
    main()
