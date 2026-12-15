"""Builds a validated BotConfig for the running app. Replaces the old PathsConfig.under /
BotConfig.default classmethods, which moved out of domain/config.py so that module holds only
literal field declarations."""

import os
from pathlib import Path

from eatventure_autobot.domain.config import BotConfig, PathsConfig
from eatventure_autobot.domain.config_validation import validate_bot_config
from eatventure_autobot.notifier.telegram import load_telegram_config_from_env


def build_paths_config(project_root: Path | None = None) -> PathsConfig:
    if project_root is None:
        package = Path(__file__).resolve().parents[1]
        checkout = package.parent.parent
        if package.parent.name == "src" and (checkout / "pyproject.toml").is_file():
            project_root = checkout
        else:
            if os.name == "nt":
                state = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
            else:
                state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
            return PathsConfig(
                project_root=package,
                assets_dir=package / "assets",
                logs_dir=state / "eatventure-autobot" / "logs",
            )
    return PathsConfig(
        project_root=project_root,
        assets_dir=project_root / "assets",
        logs_dir=project_root / "logs",
    )


def build_default_config(project_root: Path | None = None) -> BotConfig:
    config = BotConfig(
        paths=build_paths_config(project_root),
        telegram=load_telegram_config_from_env(),
    )
    validate_bot_config(config)
    return config
