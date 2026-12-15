"""The selected phone over adb: device selection, scrcpy mirror binding at startup, the Android
focus check and the game launch the crash recovery uses. The runner is injectable so tests never
touch a phone; the real one runs adb without a shell, with a timeout, and never raises."""

import logging
import re
import subprocess
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from eatventure_autobot.domain.config import DeviceConfig
from eatventure_autobot.domain.errors import CaptureError

logger = logging.getLogger(__name__)

Runner = Callable[[Sequence[str], float], tuple[int, str]]

# `adb shell` joins its arguments and hands them to the device's own shell, so a package name read
# back from the device has to be shell-inert before it is passed on. This is Android's own rule for
# package names (letter-led dotted segments of letters, digits and underscores).
_PACKAGE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)*")
_PROC_ROOT = Path("/proc")


def _scrcpy_device(process_id: int) -> str | None:
    """Read the live adb server child's serial, including children of scrcpy's worker threads."""
    process = _PROC_ROOT / str(process_id)
    try:
        if process_id <= 0 or (process / "exe").resolve(strict=True).name != "scrcpy":
            return None
        children = {
            child
            for task in (process / "task").glob("*/children")
            for child in task.read_text().split()
            if child.isdecimal()
        }
    except OSError:
        return None
    devices = set()
    for child in children:
        try:
            child_path = _PROC_ROOT / child
            if (child_path / "exe").resolve(strict=True).name != "adb":
                continue
            arguments = (
                (child_path / "cmdline")
                .read_bytes()
                .decode(errors="surrogateescape")
                .rstrip("\0")
                .split("\0")
            )
        except OSError:
            continue
        if (
            len(arguments) >= 8
            and arguments[1] == "-s"
            and arguments[3] == "shell"
            and "app_process" in arguments
            and "com.genymobile.scrcpy.Server" in arguments
            and not {"control=false", "video=false", "video_source=camera"} & set(arguments)
        ):
            devices.add(arguments[2])
    return next(iter(devices)) if len(devices) == 1 else None


@dataclass(frozen=True)
class DeviceIdentity:
    serial: str
    transport_id: str


def run_adb(argv: Sequence[str], timeout: float) -> tuple[int, str]:
    try:
        done = subprocess.run(
            list(argv), capture_output=True, text=True, timeout=timeout, check=False
        )  # fixed argv list, never a shell
    except (OSError, subprocess.SubprocessError) as exc:  # missing adb, timeout, no device
        return 127, str(exc)
    return done.returncode, done.stdout + done.stderr


class DeviceLink:
    def __init__(self, config: DeviceConfig, runner: Runner = run_adb) -> None:
        self._config = config
        self._run = runner
        self.package: str | None = None
        self.serial: str | None = config.device_serial
        self.identity: DeviceIdentity | None = None
        self._mirror: subprocess.Popen[bytes] | None = None
        self._mirror_identity: DeviceIdentity | None = None
        self._external_mirror_pid: int | None = None
        self._external_mirror_identity: DeviceIdentity | None = None
        self._focus_state: str | None = None  # last logged check_focus() verdict

    def mirror_bound(self) -> bool:
        if self._external_mirror_pid is not None:
            return (
                self.identity is not None
                and self._external_mirror_identity == self.identity
                and _scrcpy_device(self._external_mirror_pid) == self.identity.serial
            )
        return (
            self._mirror is not None
            and self._mirror.poll() is None
            and self._mirror_identity == self.identity
        )

    @property
    def mirror_pid(self) -> int | None:
        if self._external_mirror_pid is not None:
            return self._external_mirror_pid
        return self._mirror.pid if self._mirror is not None else None

    def bind_existing_mirror(self, windows: list[tuple[int, bool]]) -> int | None:
        if self.identity is None:
            return None
        owned_pid = (
            self._mirror.pid if self._mirror is not None and self._mirror.poll() is None else None
        )
        verified = {
            process_id: active
            for process_id, active in windows
            if (process_id == owned_pid and self._mirror_identity == self.identity)
            or _scrcpy_device(process_id) == self.identity.serial
        }
        # Prefer the user's mirror over a still-open mirror from an earlier bot session.
        candidates = {pid: active for pid, active in verified.items() if pid != owned_pid}
        candidates = candidates or verified
        if len(candidates) > 1:
            candidates = {pid: active for pid, active in candidates.items() if active}
            if len(candidates) != 1:
                raise CaptureError("Several selected-phone scrcpy windows are open; focus one")
        if not candidates:
            return None
        process_id = next(iter(candidates))
        self._external_mirror_pid = None if process_id == owned_pid else process_id
        self._external_mirror_identity = self.identity if process_id != owned_pid else None
        logger.info(
            "Bound %s scrcpy pid=%d to selected device %s",
            "managed" if process_id == owned_pid else "external",
            process_id,
            self.serial,
        )
        return process_id

    def select_device(self) -> bool:
        devices = self._devices()
        selected = [d for d in devices if self.serial is None or d.serial == self.serial]
        if len(selected) != 1:
            logger.error("Select one connected device explicitly; found %d", len(devices))
            return False
        self.identity = selected[0]
        self.serial = self.identity.serial
        return True

    def _devices(self) -> list[DeviceIdentity]:
        code, output = self._run(
            [self._config.adb_path, "devices", "-l"], self._config.command_timeout
        )
        if code:
            return []
        devices = []
        for line in output.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "device":
                transport = next(
                    (p.split(":", 1)[1] for p in parts[2:] if p.startswith("transport_id:")), ""
                )
                devices.append(DeviceIdentity(parts[0], transport))
        return devices

    def connected(self) -> bool:
        if self.identity is None:
            return False
        devices = self._devices()
        if self.identity in devices:
            return True
        # An adb-server restart or USB re-enumeration renumbers transport_id; rebind by serial as
        # select_device() would on Z. The mirror rebinds through _prepare_mirror on the next start.
        same = [device for device in devices if device.serial == self.identity.serial]
        if len(same) != 1:
            return False
        logger.warning(
            "Device %s moved to adb transport %s; rebinding", same[0].serial, same[0].transport_id
        )
        self.identity = same[0]
        return True

    def restart_mirror(
        self, title: str, width: int, height: int, cancelled: threading.Event
    ) -> bool:
        """Only terminate the process we launched. Never kill the shared adb server."""
        if cancelled.is_set() or not self.connected():
            return False
        self._external_mirror_pid = None
        self._external_mirror_identity = None
        self._stop_owned_mirror()
        if cancelled.is_set():
            return False
        try:
            self._mirror = subprocess.Popen(
                [
                    self._config.scrcpy_path,
                    "--serial",
                    str(self.serial),
                    "--window-title",
                    title,
                    f"--window-width={width}",
                    f"--window-height={height}",
                    "--no-audio",
                    "--video-buffer=0",
                    "--video-bit-rate=12M",
                    "--max-size=1024",
                    "--video-codec=h264",
                    "--max-fps=144",
                    "--stay-awake",
                    "--always-on-top",
                    "--turn-screen-off",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._mirror_identity = self.identity
        except OSError:
            logger.exception("Could not start selected-device scrcpy")
            return False
        return True

    def close(self) -> None:
        self._stop_owned_mirror()

    def _stop_owned_mirror(self) -> None:
        """End the scrcpy this link started (never the shared adb server). One that outlives its
        kill is logged and left to the OS, not raised out of a restart or a shutdown."""
        mirror = self._mirror
        if mirror is None or mirror.poll() is not None:
            return
        mirror.terminate()
        if self._exited(mirror):
            return
        mirror.kill()
        if not self._exited(mirror):
            logger.error("scrcpy pid=%s did not exit after kill", mirror.pid)

    def _exited(self, mirror: subprocess.Popen[bytes]) -> bool:
        try:
            mirror.wait(timeout=self._config.command_timeout)
        except subprocess.TimeoutExpired:
            return False
        return True

    def _adb(self, *args: str) -> list[str]:
        if self.serial is None:
            raise RuntimeError("No device selected")
        return [self._config.adb_path, "-s", self.serial, *args]

    def detect_package(self) -> bool:
        """Pick the one installed package matching package_hint, for the focus check and the game
        launch. Ambiguity turns both off rather than guess."""
        if self.serial is None and not self.select_device():
            return False
        code, output = self._run(
            self._adb("shell", "pm", "list", "packages"), self._config.command_timeout
        )
        if code != 0:
            logger.error(
                "Android focus check and crash recovery off: "
                "'adb shell pm list packages' failed: %s",
                output.strip(),
            )
            return False
        hint = self._config.package_hint.lower()
        found = sorted(
            {
                line.removeprefix("package:").strip()
                for line in output.splitlines()
                if line.startswith("package:") and hint in line.lower()
            }
        )
        if len(found) != 1:
            logger.error(
                "Android focus check and crash recovery off: %d packages match '%s': %s",
                len(found),
                self._config.package_hint,
                ", ".join(found) or "none",
            )
            return False
        if not _PACKAGE_NAME.fullmatch(found[0]):
            logger.error(
                "Android focus check and crash recovery off: %r is not a valid Android "
                "package name",
                found[0],
            )
            return False
        self.package = found[0]
        logger.info("Android focus check armed for package %s", self.package)
        return True

    def check_focus(self) -> bool | None:
        """Android's answer to "is the game in front?": True or False, None when adb failed or no
        package is known. One INFO line whenever the answer changes, with every mCurrentFocus line
        as evidence. Nothing acts on one False: the crash recovery (EatventureBot._recover_game)
        needs game_away_seconds of them and a fresh re-check. On 2026-12-02 two instant "game left
        the foreground" stops were false alarms, from the exactly-one-line verdict fixed below.
        Called by the poll thread and the bot thread; a race costs at most a repeated log line."""
        if self.package is None or self.serial is None:
            return None
        code, output = self._run(
            self._adb("shell", "dumpsys", "window", "displays"), self._config.command_timeout
        )
        # Older display dumps omit this field.
        if code == 0 and "mCurrentFocus=" not in output:
            code, output = self._run(
                self._adb("shell", "dumpsys", "window"), self._config.command_timeout
            )
        # Every focus line, null and multi-display ones included: a second display's line made the
        # old exactly-one-line verdict False while the game was in front.
        focused = [line.strip() for line in output.splitlines() if "mCurrentFocus=" in line]
        in_front = None if code else any(f" {self.package}/" in line for line in focused)
        state = f"adb exit {code}" if code else f"game in front={in_front}"
        if state != self._focus_state:
            self._focus_state = state
            logger.info("Android focus: %s | %s", state, " ; ".join(focused) or "no focus line")
        return in_front

    def launch_game(self) -> bool:
        """Start the game, or bring a running one back to the front: the launcher intent, never a
        force-stop, so a crashed game cold-starts and a live one keeps its state. The package
        passed _PACKAGE_NAME in detect_package, so it is shell-inert on the device."""
        if self.package is None or self.serial is None:
            return False
        code, output = self._run(
            self._adb(
                "shell", "monkey", "-p", self.package, "-c", "android.intent.category.LAUNCHER", "1"
            ),
            self._config.command_timeout,
        )
        if code:
            logger.error("Game launch failed (adb exit %d): %s", code, output.strip())
            return False
        return True
