"""Validation for BotConfig and its sections. config.py holds only literal defaults; every check
that used to live in a dataclass __post_init__ lives here instead, called explicitly by whoever
constructs a config (see runtime/config_factory.py for the app's own construction path)."""

from math import isfinite
from sys import float_info

from eatventure_autobot.domain.config import (
    BotConfig,
    BoxDetectionConfig,
    CaptureRegionConfig,
    CloseButtonConfig,
    FlowTimingConfig,
    GameRecoveryConfig,
    InputTimingConfig,
    LevelTransitionConfig,
    RedIconDetectionConfig,
    ResumeConfig,
    ScrcpyRecoveryConfig,
    ScrollConfig,
    StatsUpgradeConfig,
    StrategyConfig,
    TelegramConfig,
    ThresholdConfig,
    UpgradeStationConfig,
    WindowConfig,
)
from eatventure_autobot.domain.errors import ConfigError


def _fraction(name: str, value: float) -> None:
    if not (0.0 < value <= 1.0):
        raise ConfigError(f"{name} must be in (0, 1], got {value}")


def _positive(name: str, value: float) -> None:
    if not isfinite(value) or value < 0:
        raise ConfigError(f"{name} must be finite and >= 0, got {value}")


def validate_window(config: WindowConfig) -> None:
    if config.width <= 0 or config.height <= 0:
        raise ConfigError(f"WindowConfig size must be positive, got {config.width}x{config.height}")


def validate_scrcpy_recovery(config: ScrcpyRecoveryConfig) -> None:
    for name in (
        "red_icon_delay",
        "box_delay",
        "upgrade_delay",
        "action_settle_delay",
        "popup_probe_interval",
    ):
        _positive(name, getattr(config, name))


def validate_thresholds(config: ThresholdConfig) -> None:
    for name in (
        "match",
        "red_icon",
        "new_level_red_icon",
        "stats_red_icon",
        "upgrade_station",
        "box",
        "unlock",
        "new_level",
    ):
        _fraction(name, getattr(config, name))


def validate_red_icon_detection(config: RedIconDetectionConfig) -> None:
    if config.min_matches < 1:
        raise ConfigError(f"min_matches must be >= 1, got {config.min_matches}")
    if not config.fast_template_names:
        raise ConfigError("fast_template_names must not be empty")
    _fraction("nms_iou_threshold", config.nms_iou_threshold)


def validate_box_detection(config: BoxDetectionConfig) -> None:
    _fraction("nms_iou_threshold", config.nms_iou_threshold)
    if config.min_matches < 1:
        raise ConfigError(f"min_matches must be >= 1, got {config.min_matches}")
    if config.min_distance < 1:
        raise ConfigError(f"min_distance must be >= 1, got {config.min_distance}")
    if config.match_threads < 1:
        raise ConfigError(f"match_threads must be >= 1, got {config.match_threads}")
    if config.max_clicks_per_pass < 0:
        raise ConfigError(f"max_clicks_per_pass must be >= 0, got {config.max_clicks_per_pass}")


def validate_upgrade_station(config: UpgradeStationConfig) -> None:
    if config.hold_check_interval_min > config.hold_check_interval_max:
        raise ConfigError(
            "hold_check_interval_min must be <= hold_check_interval_max: "
            f"{config.hold_check_interval_min} > {config.hold_check_interval_max}"
        )
    _fraction("threshold_relaxation", config.threshold_relaxation)
    _fraction("candidate_nms_iou_threshold", config.candidate_nms_iou_threshold)
    if config.candidate_min_distance < 1:
        raise ConfigError(
            f"candidate_min_distance must be >= 1, got {config.candidate_min_distance}"
        )
    _positive("verify_settle_delay", config.verify_settle_delay)
    if config.disappear_position_tolerance_px < 0:
        raise ConfigError(
            "disappear_position_tolerance_px must be >= 0, got "
            f"{config.disappear_position_tolerance_px}"
        )
    for name in (
        "search_attempts",
        "verify_search_attempts",
        "disappear_confirmation_count",
        "failed_searches_before_scroll",
    ):
        if getattr(config, name) < 1:
            raise ConfigError(f"{name} must be >= 1, got {getattr(config, name)}")
    if config.max_box_only_passes < 2:
        raise ConfigError(f"max_box_only_passes must be >= 2, got {config.max_box_only_passes}")


def validate_input_timing(config: InputTimingConfig) -> None:
    if config.retry_count < 1:
        raise ConfigError(f"retry_count must be >= 1, got {config.retry_count}")
    if config.cursor_drift_tolerance_px < 0:
        raise ConfigError(
            f"cursor_drift_tolerance_px must be >= 0, got {config.cursor_drift_tolerance_px}"
        )
    for name in (
        "click_delay",
        "move_delay",
        "mouse_down_duration",
        "mouse_up_duration",
        "retry_delay",
        "hover_duration",
    ):
        _positive(name, getattr(config, name))


def validate_flow_timing(config: FlowTimingConfig) -> None:
    if config.upgrades_before_stats < 1:
        raise ConfigError(
            f"upgrades_before_stats must be >= 1, got {config.upgrades_before_stats}"
        )
    if config.state_stall_timeout_seconds < 0:
        raise ConfigError(
            f"state_stall_timeout_seconds must be >= 0, got {config.state_stall_timeout_seconds}"
        )
    if config.state_delay < 0:
        raise ConfigError(f"state_delay must be >= 0, got {config.state_delay}")
    _positive("window_relocate_interval", config.window_relocate_interval)
    _positive("metrics_log_interval", config.metrics_log_interval)


def validate_capture_regions(config: CaptureRegionConfig) -> None:
    names = ("max_search_y", "extended_search_y", "upgrade_station_search_y", "box_search_y")
    for name in names:
        if getattr(config, name) <= 0:
            raise ConfigError(f"{name} must be > 0, got {getattr(config, name)}")


def validate_stats_upgrade(config: StatsUpgradeConfig) -> None:
    _positive("click_duration", config.click_duration)
    _positive("click_delay", config.click_delay)
    _positive("mouse_down_duration", config.mouse_down_duration)
    _positive("mouse_up_duration", config.mouse_up_duration)
    _positive("panel_ready_timeout", config.panel_ready_timeout)


def validate_level_transition(config: LevelTransitionConfig, unlock_threshold: float) -> None:
    if config.confirmation_timeout <= 0:
        raise ConfigError("level_transition.confirmation_timeout must be positive")
    for name in ("search_attempts", "unlock_search_attempts"):
        if getattr(config, name) < 1:
            raise ConfigError(f"{name} must be >= 1, got {getattr(config, name)}")
    # A "greyed" match is one the gate rejected, so it has to sit strictly below the gate.
    if not 0 < config.greyed_unlock_min_conf < unlock_threshold:
        raise ConfigError(
            f"greyed_unlock_min_conf must be > 0 and < the unlock threshold ({unlock_threshold}), "
            f"got {config.greyed_unlock_min_conf}"
        )


def validate_scroll(config: ScrollConfig) -> None:
    if config.pixel_step <= 0:
        raise ConfigError(f"pixel_step must be > 0, got {config.pixel_step}")
    if config.max_cycles < 1:
        raise ConfigError(f"max_cycles must be >= 1, got {config.max_cycles}")
    if config.stall_scrolls_before_alert < 0:
        raise ConfigError(
            f"stall_scrolls_before_alert must be >= 0, got {config.stall_scrolls_before_alert}"
        )
    if config.stall_probe_scrolls < 0:
        raise ConfigError(f"stall_probe_scrolls must be >= 0, got {config.stall_probe_scrolls}")


def validate_close_button(config: CloseButtonConfig, threshold: float) -> None:
    _fraction("close_button threshold", threshold)
    if config.min_distance < 1:
        raise ConfigError(f"close_button min_distance must be >= 1, got {config.min_distance}")
    _fraction("close_button nms_iou_threshold", config.nms_iou_threshold)
    _fraction("close_button block_min_fraction", config.block_min_fraction)
    if config.block_window < 3 or not config.block_ranges:
        raise ConfigError("close_button needs block_window >= 3 and some block_ranges")
    if min(config.settle_delay, config.suppress_seconds, config.new_level_lock_seconds) < 0:
        raise ConfigError(
            "close_button settle_delay/suppress_seconds/new_level_lock_seconds must be >= 0"
        )
    if config.max_consecutive_clicks < 1:
        raise ConfigError(
            f"close_button max_consecutive_clicks must be >= 1, got {config.max_consecutive_clicks}"
        )
    if config.enabled and not config.template_names:
        raise ConfigError("close_button is enabled but template_names is empty")


def validate_game_recovery(config: GameRecoveryConfig) -> None:
    if config.stale_after_seconds <= 0:
        raise ConfigError("game_recovery.stale_after_seconds must be positive")
    if config.static_frame_delta <= 0:
        raise ConfigError(f"static_frame_delta must be > 0, got {config.static_frame_delta}")
    if config.static_recent_delta <= 0:
        raise ConfigError(f"static_recent_delta must be > 0, got {config.static_recent_delta}")
    if config.relaunch_settle_seconds < 0:
        raise ConfigError(
            f"relaunch_settle_seconds must be >= 0, got {config.relaunch_settle_seconds}"
        )
    if config.command_timeout <= 0:
        raise ConfigError(f"command_timeout must be > 0, got {config.command_timeout}")
    if config.recovery_poll_seconds <= 0:
        raise ConfigError(
            f"recovery_poll_seconds must be > 0, got {config.recovery_poll_seconds}"
        )
    if config.enabled and not (config.adb_path.strip() and config.package_hint.strip()):
        raise ConfigError("game_recovery is enabled but adb_path/package_hint is empty")


def validate_resume(config: ResumeConfig) -> None:
    if config.check_seconds <= 0:
        raise ConfigError(f"resume.check_seconds must be > 0, got {config.check_seconds}")
    if config.idle_seconds < 0:
        raise ConfigError(f"resume.idle_seconds must be >= 0, got {config.idle_seconds}")
    if config.max_attempts < 0:
        raise ConfigError(f"resume.max_attempts must be >= 0, got {config.max_attempts}")


def validate_telegram(config: TelegramConfig) -> None:
    if config.enabled and not (config.bot_token and config.chat_id):
        raise ConfigError("Telegram is enabled but bot_token/chat_id are incomplete")


def _validate_strategy(config: StrategyConfig) -> None:
    timeout = config.first_station_timeout_seconds
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not (
        0 < timeout <= float_info.max
    ):
        raise ConfigError("strategy.first_station_timeout_seconds must be finite and > 0")
    retap, limit = config.panel_retap_seconds, config.panel_wait_limit_seconds
    if not (isfinite(retap) and isfinite(limit) and 0 < retap < limit):
        raise ConfigError("strategy.panel_retap_seconds must be finite, > 0 and below "
                          "strategy.panel_wait_limit_seconds")
    _fraction("strategy.threshold", config.threshold)
    _fraction("strategy.locked_threshold", config.locked_threshold)
    _fraction("strategy.panel_threshold", config.panel_threshold)
    _fraction("strategy.marker_threshold", config.marker_threshold)
    _fraction("strategy.max_threshold", config.max_threshold)
    interval = config.target_observation_interval
    if not isfinite(interval) or interval <= 0:
        raise ConfigError("strategy.target_observation_interval must be finite and > 0")
    if not 0 < config.max_text_min_value < 255:
        raise ConfigError("strategy.max_text_min_value must be between 1 and 254")
    if config.viewport_limit < 1:
        raise ConfigError("strategy.viewport_limit must be positive")
    if config.enabled and not config.calibrated:
        raise ConfigError("Strategy requires supervised MAX/non-MAX fixture calibration")
    for layout in config.endpoint_layouts:
        endpoints = [point for point in (layout.first, layout.last) if point is not None]
        if (not layout.title_template.strip() or not endpoints
                or len(set(layout.stations)) != len(layout.stations)
                or not set(endpoints).issubset(layout.stations)
                or (len(layout.stations) > 1 and layout.first == layout.last)):
            raise ConfigError("Endpoint layout needs a title, unique stations and valid endpoints")


def validate_bot_config(config: BotConfig) -> None:
    """Validates every section of config, then the cross-section checks a single section's own
    validator can't make: a config typo here wouldn't fail loudly at startup, it would just look
    like erratic bot behavior later."""
    validate_window(config.window)
    validate_scrcpy_recovery(config.scrcpy_recovery)
    validate_thresholds(config.thresholds)
    validate_red_icon_detection(config.red_icon)
    validate_box_detection(config.box)
    validate_upgrade_station(config.upgrade_station)
    validate_input_timing(config.input_timing)
    validate_flow_timing(config.flow_timing)
    validate_capture_regions(config.capture_regions)
    validate_stats_upgrade(config.stats_upgrade)
    validate_level_transition(config.level_transition, config.thresholds.unlock)
    validate_scroll(config.scroll)
    validate_telegram(config.telegram)
    validate_game_recovery(config.game_recovery)
    validate_resume(config.resume)
    validate_close_button(config.close_button, config.thresholds.close_button)
    _validate_strategy(config.strategy)
    if config.measurement.candidate and not config.strategy.enabled:
        raise ConfigError("Candidate milestones require the calibrated strategy")
    if not config.measurement.loadout.strip():
        raise ConfigError("measurement.loadout must describe the loadout or say unknown")
    _validate_retry_budgets(config)
    if config.capture_regions.max_search_y > config.capture_regions.extended_search_y:
        raise ConfigError(
            "capture_regions.max_search_y "
            f"({config.capture_regions.max_search_y}) must be <= extended_search_y "
            f"({config.capture_regions.extended_search_y}), or the red-icon scan area silently "
            "shrinks"
        )


def _validate_retry_budgets(config: BotConfig) -> None:
    stall_timeout = config.flow_timing.state_stall_timeout_seconds
    if stall_timeout == 0:
        return
    # WAIT_FOR_UNLOCK is intentionally bounded by the watchdog itself.
    bounded_retry_budgets = (
        (
            "upgrade_station.search_attempts/search_interval",
            config.upgrade_station.search_attempts * config.upgrade_station.search_interval,
        ),
        (
            "upgrade_station.verify_search_attempts/verify_search_interval",
            config.upgrade_station.verify_search_attempts
            * config.upgrade_station.verify_search_interval,
        ),
        (
            "level_transition.search_attempts/search_interval",
            config.level_transition.search_attempts * config.level_transition.search_interval,
        ),
    )
    for name, worst_case in bounded_retry_budgets:
        if worst_case >= stall_timeout:
            raise ConfigError(
                f"{name}'s worst-case retry duration ({worst_case:.3f}s) must be less than "
                f"flow_timing.state_stall_timeout_seconds ({stall_timeout}s), or the watchdog "
                "can force-reset a state that is still legitimately retrying"
            )
