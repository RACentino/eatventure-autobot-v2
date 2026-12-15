import logging
import os
import re
import subprocess
import threading

import cv2
import numpy as np

from eatventure_autobot.capture._pywinctl_base import PyWinCtlWindowCapture
from eatventure_autobot.domain.errors import CaptureError

logger = logging.getLogger(__name__)

_SESSION_TYPE = os.getenv("XDG_SESSION_TYPE", "").lower()
if _SESSION_TYPE == "wayland" and os.getenv("DISPLAY"):
    # Force PyWinCtl onto its X11 backend so it can control an XWayland-only target.
    # Native Wayland is intentionally out of scope — see the class docstring below.
    os.environ["XDG_SESSION_TYPE"] = "x11"


def _session_facts(title: str) -> str:
    """loginctl's lock/idle hints and whether the scrcpy mirror (found by its window title: a
    separate `scrcpy --otg` process must not count) still runs: the usual suspects when the window
    vanishes or loses focus. Best effort, a couple of seconds at most, only on a self-stop."""
    facts: list[str] = []
    try:
        out = subprocess.run(
            ["loginctl", "show-session", "auto", "-p", "LockedHint", "-p", "IdleHint"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        ).stdout
        facts += [
            line.strip().lower().replace("hint", "") for line in out.splitlines() if "=" in line
        ]
    except (OSError, subprocess.SubprocessError):
        facts.append("session=?")
    try:
        mirror = subprocess.run(
            ["pgrep", "-f", "--", f"scrcpy.*{re.escape(title)}"],
            capture_output=True,
            timeout=2,
            check=False,
        )
        facts.append(f"scrcpy={'up' if mirror.returncode == 0 else 'down'}")
    except (OSError, subprocess.SubprocessError):
        facts.append("scrcpy=?")
    return " ".join(facts)


class LinuxWindowCapture(PyWinCtlWindowCapture):
    """X11 and Wayland-via-XWayland only. Native Wayland capture/input is out of scope."""

    def __init__(
        self,
        title: str,
        target_width: int,
        target_height: int,
        stop_event: threading.Event | None = None,
    ) -> None:
        if _SESSION_TYPE == "wayland" and not os.getenv("DISPLAY"):
            raise CaptureError("Wayland requires the target running through XWayland (no DISPLAY)")
        from Xlib import display

        try:
            self._xdisplay = display.Display()
        except Exception as exc:
            raise CaptureError(f"Cannot open X11 display: {exc}") from exc
        try:
            super().__init__(title, target_width, target_height, stop_event)
        except Exception:
            self._xdisplay.close()
            raise

    def describe_environment(self) -> str:
        return f"{super().describe_environment()} {_session_facts(self._title)}"

    def raise_window(self) -> bool:
        # ponytail: reads the lock state out of _session_facts' text (it also runs pgrep, a few ms,
        # and this runs once a minute at most); a typed helper only if a second caller appears.
        if "locked=yes" in _session_facts(self._title):
            return False  # a locked session cannot be driven; leave it for the person
        if "XFCE" in os.getenv("XDG_CURRENT_DESKTOP", "").upper().split(":"):
            try:
                status = subprocess.run(
                    ["xfce4-screensaver-command", "--query"],
                    capture_output=True,
                    text=True,
                    timeout=2,
                    check=False,
                    env={**os.environ, "LC_ALL": "C"},
                )
                if status.returncode == 0 and "The screensaver is active" in status.stdout:
                    wake = subprocess.run(
                        ["xfce4-screensaver-command", "--deactivate"],
                        capture_output=True,
                        timeout=2,
                        check=False,
                    )
                    if wake.returncode != 0:
                        return False
            except FileNotFoundError:
                pass  # XFCE also works without its optional screensaver installed.
            except (OSError, subprocess.SubprocessError) as exc:
                logger.warning("Cannot unblank the XFCE session: %s", exc)
                return False
        return super().raise_window()

    def _resize_hint(self) -> str:
        if _SESSION_TYPE == "wayland":
            return " Ensure the target is a floating XWayland window."
        return ""

    def capture(self, max_y: int | None = None) -> np.ndarray:
        with self._lock:
            bounds = self.get_window_rect()
            height = bounds.height if max_y is None else min(bounds.height, max_y)
            if height <= 0:
                raise CaptureError(f"Invalid capture size: {bounds.width}x{height}")
            try:
                from Xlib import X

                # Grab from the root window at the client rect's screen-absolute position,
                # not from the target window's own local (0, 0) — that origin belongs to
                # whatever X11 gives us for getHandle() (often the outer/decorated window),
                # which sits (border, title-bar) pixels above-and-left of the actual client
                # area that get_window_rect()/getClientFrame() and every click computation
                # use. Matches windows.py's mss.grab(), which already grabs by screen-
                # absolute bounds.left/top rather than a window-local origin.
                root = self._xdisplay.screen().root
                raw = root.get_image(
                    bounds.left, bounds.top, bounds.width, height, X.ZPixmap, 0xFFFFFFFF
                )
                if raw is None or len(raw.data) != height * bounds.width * 4:
                    raise ValueError("X11 returned an incomplete capture buffer")
                image = np.frombuffer(raw.data, dtype=np.uint8).reshape(height, bounds.width, 4)
            except Exception as exc:
                raise CaptureError(f"Window capture failed: {exc}") from exc
            # One C pass to a contiguous BGR copy: the same bytes as copying image[:, :, :3]
            # (whose strided view is never contiguous), ~2.7 ms -> ~0.02 ms per full frame.
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    def close(self) -> None:
        with self._lock:
            self._window = None
            try:
                self._xdisplay.close()
            except Exception:
                logger.exception("Failed to close X11 display")
