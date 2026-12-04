import logging
import os
import queue
import threading
from typing import Protocol, cast

from eatventure_autobot.domain.config import TelegramConfig

logger = logging.getLogger(__name__)

_MAX_MESSAGE_LENGTH = 4096
_HTTP_TIMEOUT_SECONDS = 5.0
_ENABLED_VARIABLE = "EATVENTURE_TELEGRAM_ENABLED"
_TOKEN_VARIABLE = "EATVENTURE_TELEGRAM_BOT_TOKEN"
_CHAT_ID_VARIABLE = "EATVENTURE_TELEGRAM_CHAT_ID"


def load_telegram_config_from_env() -> TelegramConfig:
    """Builds TelegramConfig from EATVENTURE_TELEGRAM_* env vars. Credentials are deliberately
    env-var gated and never live in domain/config.py, so they can't end up in a config dump or
    committed alongside it. Asking for Telegram without both credentials degrades to disabled (the
    bot still has to run) but says so: an unattended run that silently lost its alert channel is
    the failure this exists to make visible. Only variable names are logged, never their values."""
    requested = os.environ.get(_ENABLED_VARIABLE, "").strip().casefold() in {
        "1",
        "true",
        "yes",
        "on",
    }
    bot_token = os.environ.get(_TOKEN_VARIABLE, "").strip()
    chat_id = os.environ.get(_CHAT_ID_VARIABLE, "").strip()
    missing = [
        name
        for name, value in ((_TOKEN_VARIABLE, bot_token), (_CHAT_ID_VARIABLE, chat_id))
        if not value
    ]
    if requested and missing:
        logger.warning(
            "Telegram requested by %s but disabled: %s not set",
            _ENABLED_VARIABLE,
            " and ".join(missing),
        )
    return TelegramConfig(enabled=requested and not missing, bot_token=bot_token, chat_id=chat_id)


class _HttpSession(Protocol):
    """The slice of requests.Session this module depends on, injectable for tests."""

    def post(self, url: str, json: dict[str, object], timeout: float) -> object: ...

    def close(self) -> None: ...


class TelegramNotifier:
    def __init__(self, config: TelegramConfig, session: _HttpSession | None = None) -> None:
        self.enabled = config.enabled
        self._chat_id = config.chat_id
        self._close_timeout = config.close_timeout
        self._url = f"https://api.telegram.org/bot{config.bot_token}/sendMessage"
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._queue_limit = config.queue_maxsize
        self._admission = threading.Lock()
        self._session: _HttpSession | None = None
        self._thread: threading.Thread | None = None
        if self.enabled:
            if session is None:
                import requests

                session = cast("_HttpSession", requests.Session())
            self._session = session
            self._thread = threading.Thread(
                target=self._worker, name="telegram_notifier", daemon=True
            )
            try:
                self._thread.start()
            except RuntimeError:
                session.close()
                raise
        logger.info("Telegram notifier %s", "enabled" if self.enabled else "disabled")

    def _worker(self) -> None:
        try:
            while (message := self._queue.get()) is not None:
                try:
                    self._send(message)
                except Exception:
                    logger.exception("Unexpected Telegram worker error")
                finally:
                    self._queue.task_done()
            self._queue.task_done()
        finally:
            if self._session is not None:
                self._session.close()
                self._session = None

    def _send(self, message: str) -> None:
        if self._session is None:
            return
        try:
            response = self._session.post(
                self._url,
                json={"chat_id": self._chat_id, "text": message},
                timeout=_HTTP_TIMEOUT_SECONDS,
            )
            if not getattr(response, "ok", True):
                status = getattr(response, "status_code", "?")
                logger.error("Telegram request failed: HTTP %s", status)
        except Exception as exc:
            logger.error("Telegram request failed: %s", type(exc).__name__)

    def send_message(self, message: str) -> bool:
        text = str(message).strip()
        with self._admission:
            if not self.enabled or not text:
                return False
            if self._queue_limit > 0 and self._queue.qsize() >= self._queue_limit:
                logger.warning("Telegram queue is full; dropping notification")
                return False
            self._queue.put_nowait(text[:_MAX_MESSAGE_LENGTH])
            return True

    def notify_bot_started(self) -> None:
        self.send_message("Bot Started")

    def notify_bot_stopped(self) -> None:
        self.send_message("Bot Stopped")

    def notify_new_level(self, level_number: int, time_spent: float) -> None:
        minutes, seconds = divmod(int(time_spent), 60)
        self.send_message(
            f"{level_number}. restaurant completed! Time spent: {minutes:02d}:{seconds:02d}"
        )

    def notify_bot_self_stopped(self, reason: str, minutes: float) -> None:
        self.send_message(f"Bot stopped itself (ran {minutes:.0f} min): {reason}")

    def close(self) -> None:
        """Stops accepting new messages and lets the worker drain what's already queued
        (including a message sent moments before close(), e.g. notify_bot_stopped()) before
        exiting, bounded by close_timeout — it does not discard pending messages outright."""
        with self._admission:
            if not self.enabled:
                return
            self.enabled = False
            self._queue.put_nowait(None)
        if self._thread is not None:
            self._thread.join(timeout=self._close_timeout)
            if self._thread.is_alive():
                logger.warning("Telegram notifier did not stop before timeout")
