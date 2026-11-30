# Eatventure Autobot

A deterministic OpenCV screen-automation bot for the mobile game *Eatventure*, driving an Android
device mirrored through [scrcpy](https://github.com/Genymobile/scrcpy). It runs a finite state
machine over masked template matching with an HSV colour gate, and sends only guarded
mouse input into a focused, exactly-sized target window.

This rewrite merges the behaviour of two earlier versions. See [validation](VALIDATION.md)
for the accepted results, verification evidence and remaining limitations.
For future AI-assisted development, start with [the project handover](Handover.md).

## Requirements

- **Python 3.12+** (developed and tested on 3.14)
- **scrcpy** and **adb** on `PATH`
- An Android device with USB debugging enabled
- **Windows**, **Linux/X11**, or **Linux/Wayland via XWayland**

Native Wayland is deliberately out of scope: capture and global input there need portal/PipeWire
and libei paths that have not been shown to work reliably for pixel-exact template matching. On a
Wayland session, run the target under XWayland (below).

## Install

```bash
pip install -e .            # add [linux] or [windows] for the platform capture backend
pip install -e ".[linux]"   # PyWinCtl + python-xlib
pip install -e ".[windows]" # mss
```

## Running

The bot uses a 360×780 client area. On Linux, starting the bot adopts an existing scrcpy window
for the selected phone, including one with a custom title or launched with `--select-usb`.
It verifies the live server's device serial and binds by process ID. If several user mirrors
match, focus the one to use. If none matches, the bot launches its managed `EatventureAuto`
window and waits for it to open. Set `GameRecoveryConfig.device_serial` when more
than one phone is connected. An active session remembers the selected serial across USB disconnects.
It can rebind when ADB uniquely identifies the same authorized phone on its new transport.
Only the bot's own scrcpy process can be restarted, and its command never
uses `--kill-adb-on-close`. The bot leaves your external scrcpy process running on shutdown or
recovery. Existing-window device verification currently uses Linux `/proc`; Windows retains the
managed-launch path.

Start the bot with the commands below; it selects the device before adopting or launching scrcpy.
See [candidate validation](VALIDATION.md) for calibration and throughput checks.

The default `timed` station order searches upwards for FIRST. It ranks red upgrade arrows and
station footprints together, including stations high on the screen that need a camera pan before
a safe tap. FIRST is the highest station, with ties going left. LAST is the lowest, with ties
going right. The bot remembers a station across measured camera movement and verifies its current
position before pressing it.

FIRST gets 120 active seconds from its first verified panel. Set
`StrategyConfig.first_station_max_timeout_seconds` in `src/eatventure_autobot/domain/config.py`
to change this window. Fractions of a second are accepted. Zero selects a helper immediately
when FIRST is unfinished. Stopped time is excluded.

* If FIRST reaches MAX before the deadline, the bot surveys down to the camera limit for LAST.
* At the deadline, the bot opens another visible unfinished station, preferring the lowest and
  then rightmost. It searches nearby if necessary and stays with that station through MAX.
  A restaurant with only one unfinished station continues on FIRST.
* After the helper reaches MAX, the bot surveys down for LAST, then finishes the remaining
  stations in reverse order, including a deferred FIRST.

The FIRST survey and the post-helper LAST survey finish after two settled pans reveal no better
station, or at a verified camera limit. Set `StrategyConfig.camera_edge_checks_first=True` to
require the full upper camera limit for FIRST. Station selection and camera travel stay bounded.

Managed scrcpy uses the recorded test profile: always-on-top, screen-off, 360×780, no audio,
stay-awake, H.264, zero video buffering, 12M bitrate, maximum 144 FPS and maximum dimension 1024.
It binds the selected serial explicitly and keeps the shared ADB server alive on close.

**Windows**
```powershell
eatventure-autobot
```

**Linux (X11)**
```bash
eatventure-autobot
```

**Linux (Wayland, through XWayland)**
```bash
SDL_VIDEODRIVER=x11 eatventure-autobot
```

On a tiling compositor, make the scrcpy window floating so the 360×780 client size can be applied.

### Controls

| Key | Action |
| --- | --- |
| `Z` | Prime → start → stop. First press asks how many in-game events are active (this selects a forbidden zone protecting the event banner); focus the scrcpy window and press `Z` again to start. |
| `M` | Toggle Fast/Normal red-icon matching (only while stopped) |
| `X` | Log the cursor position relative to the target window |
| `P` | Exit cleanly |

Hotkeys are global — they work regardless of which window has focus. The bot refuses to start, and
stops itself, whenever the target window is not in the foreground.

Fast mode starts with one red-icon template. It checks the other variants at unmatched red
station badges on the same frame, even when a clear arrow is already visible. Normal mode
requires multiple templates to agree on the location. Both modes check the glyph and its red
surround. A faint profile exclamation also uses the avatar button beneath it. Before clicking a
faint world target or a station recovered by the extra variants, the bot checks for a popup and
verifies the target on a fresh capture.
Station search also tries Normal mode when Fast finds only faint or protected world candidates.
The stats reader recognizes a pulsing badge on the first eligible frame using the bright HUD
button, arrow glyph and Normal template agreement. A fresh check precedes a pulse-triggered tap.

After opening a station, the bot checks the panel as it appears. A moving Unlock control must
settle before purchase. An Upgrade hold requires a visible Level header and a verified button.
Open and Okay are distinguished by their lettering. MAX text uses the brightness of its panel.
Borderline crate matches need visible lid slats and confirmation on a fresh capture before a tap.
Crates and badges wait for an active station hold or stats burst to finish.

Automatic mirror/environment recovery retains the current MAX-proven phase and discards old
tap coordinates. The timed order also retains its route and remaining timer across a manual
pause. A process restart reacquires FIRST. Reconstructing an already-MAX
FIRST after personal gameplay or a successful game relaunch remains a limitation when its built
station cannot be recognized;
the loot-box counter is never used as a restaurant identifier. For predictable ordering, start
at a restaurant Open or city Welcome screen.

The November 19 run used the earlier station order. Five confirmed restaurants took
46.08, 76.55, 129.21, 135.70 and 121.35 seconds (101.78-second average). A sixth used another
352.71 seconds before manual takeover, for 14 minutes 21.59 seconds overall; its completion was
not confirmed. These results do not establish a complete-city average or 48/72-hour reliability.

### Measure normal sessions

Run `python tools/progress.py` from the project directory to see confirmed restaurants per city,
per active hour, per available hour and in the preceding 24 hours. An available hour includes
active play and connected technical recovery. A personal takeover keeps prior clears and ends the
current city timing sample. The report also counts complete cities per active hour, per available
hour and in the preceding 24 hours. Full cities run from one verified Welcome to the next.

To compare station orders during ordinary play, start the usual launcher with a label for the
equipment you are actually wearing. Use the same label while the equipment stays the same.

```bash
EATVENTURE_STATION_ORDER=compare EATVENTURE_LOADOUT="my usual gear" eatventure-autobot
```

The bot alternates at verified city boundaries. The cash-relief order permits one attempt per
restaurant after the named FIRST station shows two cash locks separated by a stats and worker
pass. It can buy the ordinary cash Unlock of a nearby visible footprint, then returns to FIRST.
Manual starts in the middle of a restaurant wait for an observed arrival before trying a detour.

The report compares six pairs from the same build, matching the sequence of observed station MAX
counts and sampled boost exposure. It shows the timing goals and asks for a check of equipment,
wrong inputs and false clears before recommending an order. Select a proven order explicitly with
`EATVENTURE_STATION_ORDER=strict` or `EATVENTURE_STATION_ORDER=cash-relief`.

Set `EATVENTURE_PROFILE=1` for a normal session to log cumulative wall seconds and seconds per
confirmed clear for capture, matching, device checks, waits, input, persistence and recovery.
Hold time is split by the latest observed control state. Each confirmation and shutdown writes a
ranked summary to `logs/bot.log`. `EATVENTURE_DETAILED=1` enables additional diagnostic scans and
per-state timings.

## Configuration

`BotConfig` (`src/eatventure_autobot/domain/config.py`) holds all calibration as validated, frozen
dataclasses: thresholds, HSV gates, timings, click targets, capture regions, scroll behaviour and
forbidden zones. The application validates these settings in its configuration factory at startup.
Call `validate_bot_config` after constructing a custom configuration.

Telegram notifications (start/stop/level-complete) are optional and credentials come only from the
environment — never commit a token:

```bash
export EATVENTURE_TELEGRAM_ENABLED=true
export EATVENTURE_TELEGRAM_BOT_TOKEN=...
export EATVENTURE_TELEGRAM_CHAT_ID=...
```

Incomplete credentials disable Telegram with a warning. Logs rotate under `logs/` and fall back to
console-only if the log file cannot be opened.

## Architecture

Built bottom-up, each layer depending only on the one beneath it:

| Layer | Package | Responsibility |
| --- | --- | --- |
| Foundation | `domain/` | `State`, types, validated `BotConfig`, error taxonomy, and the `Protocol` contracts every backend implements |
| Modules | `capture/`, `input/`, `detection/`, `notifier/`, `resilience/`, `state/` | Isolated engines: per-platform capture, `pynput` input, the OpenCV matcher, Telegram, the stall watchdog, and the pure per-state decision functions |
| Orchestration | `runtime/`, `main.py` | `GameVision` (semantic screen reads), `EatventureBot` (handlers and step loop), and the composition root |

`runtime/bot.py` manages the bot lifecycle and dispatches states. Handlers in
`runtime/_handlers.py` perform capture and input work. The decision functions in
`state/transitions.py` accept observations and update flow state without hardware.

An unreadable station panel releases the mouse and returns the bot to station search in the
same phase. After an exhausted station search, the bot watches for a visible target. On a
recognized restaurant it retries the bounded camera pass after 60, 120 and 240 seconds, then
every 300 seconds. When the screen is unrecognized at the stall check, it waits for fresh
visual evidence before sending input.

With automatic recovery enabled, the bot watches the selected Android device while gameplay
is paused. If Eatventure is in the background, it waits for you to return. When Android
confirms the game process has exited and the selected mirror is ready, the bot launches it
and resumes on the first recognizable game screen. If you bring a healthy mirror back to the
foreground, the bot can resume immediately. Before raising or repairing the mirror itself, it
waits for 60 seconds of desktop inactivity. A deliberate pause cancels pending recovery and
requires a fresh `Z` start. A frozen game with a live process stays under observation.

## Development

```bash
pytest                              # includes the live X11 window test when DISPLAY is set
pytest --ignore=tests/test_capture_linux.py  # offline, without desktop interaction
ruff check src tests tools           # lint
mypy                                # strict source type checking
```

`tests/fixtures/red_icons/` holds real 360×780 scrcpy-resolution frames replayed through the actual
detection pipeline against a verified baseline, so any change that moves a detection fails loudly.
`tests/test_capture_linux.py` exercises the real X11 backend against a live window and skips itself
where no display is available.

> **Note for external drives:** exFAT and similar filesystems do not support symlinks, so
> `python -m venv` fails inside a checkout on one. Create the virtualenv elsewhere (for example
> under `~/.venvs/`) and point it at the repo with an editable install.

## Disclaimer

For educational purposes. Automating a game may violate its terms of service and could result in
account restrictions. Use at your own risk.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
