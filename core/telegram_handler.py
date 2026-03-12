import asyncio
import threading
import time
from collections.abc import Callable
from typing import Any

from telegram import InputFile, Update
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)


class TelegramHandler:
    def __init__(self, bot_token: str, authorized_chat_ids: list[int], logger):
        self.bot_token = bot_token
        self.authorized_chat_ids = set(authorized_chat_ids)
        self.logger = logger

        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._app: Application | None = None
        self._polling_started = threading.Event()

        self.query_callback: Callable[[str, int], Any] | None = None
        self.status_callback: Callable[[int], str] | None = None
        self.snapshot_callback: Callable[[int], str | None] | None = None
        self.stats_callback: Callable[[int], str] | None = None
        self.stop_callback: Callable[[int], str] | None = None

    def register_commands(
        self,
        query_callback: Callable[[str, int], Any],
        status_callback: Callable[[int], str],
        snapshot_callback: Callable[[int], str | None],
        stats_callback: Callable[[int], str],
        stop_callback: Callable[[int], str],
    ) -> None:
        self.query_callback = query_callback
        self.status_callback = status_callback
        self.snapshot_callback = snapshot_callback
        self.stats_callback = stats_callback
        self.stop_callback = stop_callback

    def _is_authorized(self, chat_id: int) -> bool:
        return chat_id in self.authorized_chat_ids

    async def _reject_if_unauthorized(self, update: Update) -> bool:
        chat_id = update.effective_chat.id if update.effective_chat else 0
        if not self._is_authorized(chat_id):
            if update.message:
                await update.message.reply_text("Unauthorized chat ID.")
            self.logger.warning("Unauthorized Telegram access from chat_id=%s", chat_id)
            return True
        return False

    async def _on_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if await self._reject_if_unauthorized(update):
            return
        text = (
            "SENTINEL Commands\n"
            "/status - system + analysis status\n"
            "/snapshot - send current snapshot\n"
            "/ask <question> - ask about live scene\n"
            "/stats - uptime + counters\n"
            "/stop - graceful stop\n"
            "/kill - emergency stop"
        )
        await update.message.reply_text(text)

    async def _on_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if await self._reject_if_unauthorized(update):
            return
        chat_id = update.effective_chat.id
        msg = self.status_callback(chat_id) if self.status_callback else "Status unavailable"
        await update.message.reply_text(msg)

    async def _on_snapshot(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if await self._reject_if_unauthorized(update):
            return
        chat_id = update.effective_chat.id
        path = self.snapshot_callback(chat_id) if self.snapshot_callback else None
        if not path:
            await update.message.reply_text("No snapshot available.")
            return
        with open(path, "rb") as f:
            await update.message.reply_photo(photo=InputFile(f))

    async def _on_ask(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if await self._reject_if_unauthorized(update):
            return
        chat_id = update.effective_chat.id
        question = " ".join(context.args).strip()
        if not question:
            await update.message.reply_text("Usage: /ask <question>")
            return
        await update.message.reply_text("Analyzing live feed...")
        if self.query_callback:
            self.query_callback(question, chat_id)

    async def _on_stats(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if await self._reject_if_unauthorized(update):
            return
        chat_id = update.effective_chat.id
        msg = self.stats_callback(chat_id) if self.stats_callback else "Stats unavailable"
        await update.message.reply_text(msg)

    async def _on_stop(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if await self._reject_if_unauthorized(update):
            return
        chat_id = update.effective_chat.id
        msg = self.stop_callback(chat_id) if self.stop_callback else "Stop unavailable"
        await update.message.reply_text(msg)

    async def _on_kill(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if await self._reject_if_unauthorized(update):
            return
        chat_id = update.effective_chat.id
        msg = self.stop_callback(chat_id) if self.stop_callback else "Kill unavailable"
        await update.message.reply_text(msg)

    async def _on_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if await self._reject_if_unauthorized(update):
            return
        if not update.message or not update.message.text:
            return
        chat_id = update.effective_chat.id
        await update.message.reply_text("Analyzing live feed...")
        if self.query_callback:
            self.query_callback(update.message.text.strip(), chat_id)

    def _build_app(self) -> Application:
        app = ApplicationBuilder().token(self.bot_token).build()
        app.add_handler(CommandHandler("help", self._on_help))
        app.add_handler(CommandHandler("status", self._on_status))
        app.add_handler(CommandHandler("snapshot", self._on_snapshot))
        app.add_handler(CommandHandler("ask", self._on_ask))
        app.add_handler(CommandHandler("stats", self._on_stats))
        app.add_handler(CommandHandler("stop", self._on_stop))
        app.add_handler(CommandHandler("kill", self._on_kill))
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self._on_text))
        return app

    def start_polling(self) -> None:
        def _run() -> None:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._app = self._build_app()
            try:
                self._app.run_polling(
                    stop_signals=None,
                    close_loop=False,
                    bootstrap_retries=-1,
                )
                self._polling_started.set()
            except Exception as exc:  # pylint: disable=broad-except
                self.logger.error("Telegram polling failed: %s", exc)
                time.sleep(2)

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()

    def _run_coro(self, coro):
        if not self._loop:
            return None
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=15)

    def send_message(self, text: str, chat_id: int | None = None) -> None:
        if not self._app or not self._loop:
            return
        targets = [chat_id] if chat_id is not None else list(self.authorized_chat_ids)
        for target in targets:
            try:
                self._run_coro(self._app.bot.send_message(chat_id=target, text=text))
            except Exception as exc:  # pylint: disable=broad-except
                self.logger.error("Failed to send Telegram message: %s", exc)

    def send_alert(self, message: str, image_path: str | None = None) -> None:
        self.send_alert_bundle(message, image_path=image_path, video_path=None)

    def send_clip(self, video_path: str, caption: str | None = None) -> None:
        if not self._app or not self._loop:
            return
        for target in self.authorized_chat_ids:
            try:
                with open(video_path, "rb") as f:
                    self._run_coro(
                        self._app.bot.send_video(chat_id=target, video=InputFile(f), caption=caption)
                    )
            except Exception as exc:  # pylint: disable=broad-except
                self.logger.error("Failed to send Telegram clip: %s", exc)

    def send_alert_bundle(self, message: str, image_path: str | None = None, video_path: str | None = None) -> None:
        if not self._app or not self._loop:
            return
        for target in self.authorized_chat_ids:
            try:
                if image_path:
                    with open(image_path, "rb") as f:
                        self._run_coro(
                            self._app.bot.send_photo(chat_id=target, photo=InputFile(f), caption=message)
                        )
                else:
                    self._run_coro(self._app.bot.send_message(chat_id=target, text=message))

                if video_path:
                    with open(video_path, "rb") as f:
                        self._run_coro(
                            self._app.bot.send_video(
                                chat_id=target,
                                video=InputFile(f),
                                caption="Event evidence clip",
                            )
                        )
            except Exception as exc:  # pylint: disable=broad-except
                self.logger.error("Failed to send Telegram alert bundle: %s", exc)

    def stop_polling(self) -> None:
        if self._app and self._loop:
            try:
                self._run_coro(self._app.stop())
            except Exception as exc:  # pylint: disable=broad-except
                self.logger.warning("Telegram stop warning: %s", exc)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)
