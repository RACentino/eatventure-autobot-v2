"""Small atomic summary. Only observed runtime is credited; process gaps never are."""

import hashlib
import importlib
import importlib.metadata
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from eatventure_autobot.domain.config import BotConfig
from eatventure_autobot.domain.state import BoostLevel

logger = logging.getLogger(__name__)
CATEGORIES = ("active", "recovery", "manual", "disconnected", "error")
COMPARISON_ORDERS = ("strict", "cash-relief")
STATION_ORDERS = (*COMPARISON_ORDERS, "timed")
BOOST_SAMPLE_INTERVAL_S = 5.0
BOOST_EVIDENCE_MAX_AGE_S = 15.0
_DAY_SECONDS = 24 * 60 * 60
_MAX_WRITE_RETRY_SECONDS = 60.0


def candidate_identity(config: BotConfig, fingerprint: str) -> tuple[str, str]:
    root = config.paths.project_root
    digest = hashlib.sha256(fingerprint.encode())
    digest.update(f"{sys.implementation.name}:{sys.version}:{sys.platform}".encode())
    for distribution in ("opencv-python", "numpy", "pynput", "requests", "PyWinCtl",
                         "python-xlib", "mss"):
        try:
            installed = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            installed = "missing"
        digest.update(f"{distribution}=={installed}\n".encode())
    for path in sorted([*root.glob("src/**/*.py"), *config.paths.assets_dir.glob("*.png"),
                        root / "pyproject.toml"]):
        if path.is_file():
            digest.update(os.path.relpath(path, root).encode())
            digest.update(path.read_bytes())
    try:
        result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=False)
        revision = result.stdout.strip() if result.returncode == 0 else "unversioned"
    except OSError:
        revision = "unversioned"
    return digest.hexdigest()[:20], revision


class ProgressLedger:
    def __init__(
        self, path: Path, identity: str, *, revision: str, config: str,
        loadout: str, candidate: bool, clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time, detailed: bool = True,
        order_mode: str = "strict",
    ) -> None:
        if order_mode not in (*STATION_ORDERS, "compare"):
            raise ValueError(f"Unknown station order mode: {order_mode}")
        self.path, self.identity = path, identity
        self.detailed = detailed
        self.order_mode = order_mode
        self._clock, self._wall_clock = clock, wall_clock
        self._at, self._wall = clock(), wall_clock()
        self._saved_at = self._at
        self._retry_at: float | None = None
        self._retry_delay = 0.0
        self.category = "manual"
        self.boost = BoostLevel.UNKNOWN
        self._boost_observed_at = self._at
        self._closed = False
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_file = path.with_suffix(".lock").open("a+b")
        try:
            if os.name == "nt":
                msvcrt = importlib.import_module("msvcrt")
                self._lock_file.write(b"\0")
                self._lock_file.flush()
                self._lock_file.seek(0)
                msvcrt.locking(self._lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._lock_file.close()
            raise RuntimeError(f"Another bot owns progress summary: {path}") from None
        self.data: dict[str, Any] = {"version": 1, "candidates": {}}
        try:
            try:
                contents = path.read_text()
            except FileNotFoundError:
                pass
            else:
                self.data = json.loads(contents)
                self._validate_summary()
        except Exception:
            self._lock_file.close()
            raise
        self.record = self.data["candidates"].setdefault(identity, {
            "revision": revision, "config": config, "loadout": loadout, "candidate": candidate,
            "seconds": dict.fromkeys(CATEGORIES, 0.0), "completions": 0, "days": {},
            "boosts": {}, "city_boundaries": 0, "last_city_active_s": None,
            "complete_city_active_s": [],
        })
        if not detailed:
            self.record["detailed"] = False
        self.record["last_city_active_s"] = None
        self.record["last_city_boost_active_s"] = None
        self.record["pending_transition"] = False  # never infer an unseen process-gap transition
        self.record["order_mode"] = order_mode
        self.station_order: str = (
            ("cash-relief" if self.record.get("station_order") == "cash-relief" else "strict")
            if order_mode == "compare" else order_mode
        )
        orders = self.record.setdefault("orders", {})
        for order in (STATION_ORDERS if order_mode == "timed" else COMPARISON_ORDERS):
            orders.setdefault(order, {"active_s": 0., "recovery_s": 0., "completions": 0,
                                      "completed_cities": 0})
            if "city_tracking_start_seconds" in self.record:
                self.record["city_tracking_start_seconds"].setdefault(
                    order, {"active_s": 0., "recovery_s": 0.},
                )
        self.record.setdefault("recent_confirmations", [])
        self.record.setdefault("throughput_since", self._wall)
        self.record.setdefault("cities", [])
        self.record.setdefault("restaurant_intervals", [])
        if "completed_cities" not in self.record:
            # Retained city examples may be truncated. Start lifetime counts and their time
            # denominators together, without inferring unobserved history.
            orders = self.record["orders"]
            self.record["city_tracking_since"] = self._wall
            self.record["city_tracking_start_seconds"] = {
                order: {"active_s": totals["active_s"], "recovery_s": totals["recovery_s"]}
                for order, totals in orders.items()
            }
            self.record["completed_cities"] = 0
            self.record["recent_city_completions"] = []
            for totals in orders.values():
                totals["completed_cities"] = 0
        self._city: dict[str, Any] | None = None
        self._city_start_at = self._at
        self._continued = False
        self._restaurant_start: tuple[float, float] | None = None
        self._station_count = 0
        # A final departure can confirm after its completed city has been appended to the summary.
        self._pending_city: dict[str, Any] | None = None
        self._pending_order = self.station_order
        self._pending_station_count = 0

    def _validate_summary(self) -> None:
        if self.data.get("version") != 1 or not isinstance(self.data.get("candidates"), dict):
            raise ValueError(f"Invalid progress summary: {self.path}")
        for record in self.data["candidates"].values():
            for category in CATEGORIES:
                value = record["seconds"][category]
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid {category} runtime in {self.path}")
            if not isinstance(record["completions"], int) or record["completions"] < 0:
                raise ValueError(f"Invalid completion count in {self.path}")
            if record.get("station_order", "strict") not in STATION_ORDERS:
                raise ValueError(f"Invalid station order in {self.path}")

    def _record_boost_seconds(self, boost: BoostLevel, seconds: float) -> None:
        if self._city is not None and self.category == "active" and seconds:
            boosts = self._city["boost_active_s"]
            boosts[boost.value] = boosts.get(boost.value, 0.) + seconds
        if self.detailed:
            bucket = self.record["boosts"].setdefault(boost.value, {
                "active": 0.0, "recovery": 0.0, "completions": 0,
            })
            bucket[self.category] += seconds

    def checkpoint(
        self, category: str | None = None, boost: BoostLevel | None = None, *, persist: bool = True,
    ) -> None:
        if category is not None and category not in CATEGORIES:
            raise ValueError(f"Unknown runtime category: {category}")
        category_changed = category is not None and category != self.category
        save_change = category_changed or (
            self.detailed and boost is not None and boost != self.boost
        )
        now, wall = self._clock(), self._wall_clock()
        seconds = max(0.0, now - self._at)
        self.record["seconds"][self.category] += seconds
        if self.category in ("active", "recovery"):
            duration = self.category + "_s"
            self.record["orders"][self.station_order][duration] += seconds
            if self._city is not None:
                self._city[duration] += seconds
            observed_s = seconds
            if self.order_mode == "compare" and self.boost != BoostLevel.UNKNOWN:
                expires_at = self._boost_observed_at + BOOST_EVIDENCE_MAX_AGE_S
                observed_s = min(seconds, max(0., expires_at - self._at))
                if observed_s < seconds:
                    self._record_boost_seconds(BoostLevel.UNKNOWN, seconds - observed_s)
            self._record_boost_seconds(self.boost, observed_s)
        self._at, self._wall = now, wall
        if category is not None:
            self.category = category
        if boost is not None:
            self.boost = boost
            self._boost_observed_at = now
        if self.order_mode == "compare" and (
            self.category != "active" or now - self._boost_observed_at >= BOOST_EVIDENCE_MAX_AGE_S
        ):
            self.boost = BoostLevel.UNKNOWN
        if category_changed and category in ("manual", "disconnected", "error"):
            self.interrupt_city()
        if save_change:
            logger.info("Runtime category=%s candidate=%s boost=%s loadout=%s",
                        self.category, self.identity, self.boost.value, self.record["loadout"])
        if persist and (save_change or (self.detailed and now - self._saved_at >= 5)):
            self.save()

    def transition_attempt(self) -> None:
        if not self.record["pending_transition"]:
            self._pending_city = self._city
            self._pending_order = self.station_order
            self._pending_station_count = self._station_count if self._restaurant_start else 0
        self.record["pending_transition"] = True
        self.save()

    def cancel_transition(self) -> None:
        if self.record["pending_transition"]:
            self.record["pending_transition"] = False
            self.save()
            if self._pending_city is not None and self._pending_city is self._city:
                # The restaurant may have changed unseen during the confirmation timeout.
                self.interrupt_city()
            self._pending_city = None
            self._restaurant_start = None
            self._station_count = 0

    def _record_recent(self, key: str, timestamp: float) -> None:
        recent = self.record[key]
        cutoff = self._wall - _DAY_SECONDS
        recent[:] = [stamp for stamp in recent if stamp > cutoff]
        if timestamp > cutoff:
            recent.append(timestamp)

    def _count_completed_city(self, city: dict[str, Any]) -> None:
        if city["verified_boundaries"] and city["completions"] > 0:
            self.record["completed_cities"] += 1
            self.record["orders"][city["order"]]["completed_cities"] += 1
            self._record_recent("recent_city_completions", city["ended_at"])

    def confirm_transition(self) -> bool:
        if not self.record["pending_transition"]:
            return False
        self.checkpoint()
        self.record["pending_transition"] = False
        self.record["completions"] += 1
        day = datetime.fromtimestamp(self._wall).date().isoformat()
        self.record["days"][day] = self.record["days"].get(day, 0) + 1
        self.record["orders"][self._pending_order]["completions"] += 1
        self._record_recent("recent_confirmations", self._wall)
        if self._pending_city is not None:
            self._pending_city["completions"] += 1
            self._pending_city["restaurant_mix"].append(self._pending_station_count)
            if self._pending_city["pending_confirmation"]:
                self._pending_city["pending_confirmation"] = False
                self._count_completed_city(self._pending_city)
        active = self.record["seconds"]["active"]
        if self._restaurant_start is not None:
            started, active_start = self._restaurant_start
            intervals = self.record["restaurant_intervals"]
            intervals.append({"order": self._pending_order, "active_s": active - active_start,
                              "wall_s": self._at - started})
            del intervals[:-100]
        self._restaurant_start = self._at, active
        self._station_count = 0
        self._pending_city = None
        if self._continued:
            self.record["awaiting_city_entry"] = False
            self._continued = False
        if self.detailed:
            bucket = self.record["boosts"].setdefault(self.boost.value, {
                "active": 0.0, "recovery": 0.0, "completions": 0,
            })
            bucket["completions"] += 1
        self.save()
        return True

    def station_maxed(self) -> None:
        self._station_count += 1

    def interrupt_city(self) -> None:
        """A takeover ends the open sample; its already confirmed clears remain credited."""
        self._city = None
        self._pending_city = None
        self._continued = False
        self._restaurant_start = None
        self._station_count = 0
        if self.order_mode == "compare":
            self.boost = BoostLevel.UNKNOWN
        self.record["last_city_active_s"] = self.record["last_city_boost_active_s"] = None

    def city_continued(self) -> None:
        self._continued = True

    def restaurant_entered(self) -> None:
        """An observed Open after the accepted Continue re-arms the Welcome detector."""
        if self.record["pending_transition"]:
            # The confirmation flow requires two consecutive Opens before rearming this boundary.
            return
        if self.record.get("awaiting_city_entry"):
            if self._city is not None and not self._continued:
                return
            self.record["awaiting_city_entry"] = False
            self._continued = False
            self.save()
        if self._restaurant_start is None:
            self.checkpoint()
            self._restaurant_start = self._at, self.record["seconds"]["active"]

    def city_boundary(self, *, verified: bool = False) -> None:
        """Screen-driven Welcomes need a Continue and an Open before another can score."""
        if verified and self.record.get("awaiting_city_entry"):
            return
        self.checkpoint()
        self.record["city_boundaries"] += 1
        if self._city is not None:
            city = self._city
            city["ended_at"] = self._wall
            city["wall_s"] = self._at - self._city_start_at
            city["verified_boundaries"] = city["verified_boundaries"] and verified
            city["pending_confirmation"] = city is self._pending_city
            if not city["pending_confirmation"]:
                self._count_completed_city(city)
            self.record["cities"].append(city)
            del self.record["cities"][:-100]
            if self.detailed:
                self.record["complete_city_active_s"].append(city["active_s"])
                del self.record["complete_city_active_s"][:-100]
                samples = self.record.setdefault("complete_city_samples", [])
                samples.append({"active_s": city["active_s"],
                                "boost_active_s": city["boost_active_s"]})
                del samples[:-100]
        if self.order_mode == "compare":
            self.station_order = (
                "cash-relief" if self.record.get("station_order") == "strict" else "strict"
            )
        self.record["station_order"] = self.station_order
        self.record["awaiting_city_entry"] = verified
        self._continued = False
        self._city_start_at = self._at
        self._city = {"order": self.station_order, "started_at": self._wall, "active_s": 0.,
                      "recovery_s": 0., "completions": 0, "restaurant_mix": [],
                      "boost_active_s": {}, "pending_confirmation": False,
                      "verified_boundaries": verified}
        if not self.record["pending_transition"]:
            self._restaurant_start = None
        self._station_count = 0
        if self.detailed:
            self.record["last_city_active_s"] = self.record["seconds"]["active"]
            self.record["last_city_boost_active_s"] = {
                name: bucket["active"] for name, bucket in self.record["boosts"].items()
            }
        self.save()

    def retry_pending(self) -> None:
        if self._retry_at is not None and self._clock() >= self._retry_at:
            self.save()

    def save(self) -> None:
        if self._closed:
            raise RuntimeError(f"Progress ledger is closed: {self.path}")
        if self._retry_at is not None and self._clock() < self._retry_at:
            return
        try:
            self._write_atomic()
        except OSError as exc:
            self._retry_delay = min(_MAX_WRITE_RETRY_SECONDS, max(1.0, 2 * self._retry_delay))
            self._retry_at = self._clock() + self._retry_delay
            logger.warning("Progress write failed for %s (%s). Retrying in %.0f s",
                           self.path, exc, self._retry_delay)
        else:
            self._saved_at = self._clock()
            self._retry_at = None
            self._retry_delay = 0.0

    def _write_atomic(self) -> None:
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as out:
                temporary = out.name
                json.dump(self.data, out, sort_keys=True, allow_nan=False)
                out.flush()
                os.fsync(out.fileno())
            if not os.path.samestat(os.fstat(self._lock_file.fileno()),
                                    os.stat(self._lock_file.name)):
                raise OSError("Progress directory no longer contains the held lock")
            os.replace(temporary, self.path)
            temporary = None
        finally:
            if temporary is not None:
                try:
                    Path(temporary).unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("Could not remove temporary progress file %s (%s)",
                                   temporary, exc)

    def close(self) -> None:
        if not self._closed:
            try:
                self.checkpoint(persist=False)
                self._retry_at = None  # Allow a final write during backoff.
                self.save()
                if self._retry_at is not None:
                    logger.error("Progress unsaved at shutdown for %s (%d confirmed restaurants "
                                 "in memory)", self.path, self.record["completions"])
            finally:
                self._closed = True
                self._lock_file.close()
