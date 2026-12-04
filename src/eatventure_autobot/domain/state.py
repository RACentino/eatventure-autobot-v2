from enum import Enum, IntEnum, StrEnum, auto


class PauseReason(Enum):
    MANUAL = "manual"
    DISCONNECTED = "disconnected"
    RECOVERY = "recovery"
    ERROR = "error"


class GameplayPhase(Enum):
    FIRST = "first"
    # The first station missed strategy.first_station_timeout_seconds: alternate between it and
    # the furthest viable station below it until both are MAX, then LAST.
    ALTERNATE = "alternate"
    LAST = "last"
    REVERSE_MIDDLE = "reverse_middle"


class DetourRole(IntEnum):
    """The two stations of the ALTERNATE phase; indexes FlowContext.detour_stations."""

    FIRST = 0
    SECOND = 1


class NewLevelRoute(StrEnum):
    """How a New Level attempt was entered (diagnostics: the metrics line's nl_routes)."""

    FOOTER = "footer"  # the footer badge: renovation confirmation
    OPEN = "open"  # the new restaurant's own Open/Unlock sequence
    OTHER = "other"  # an attempt that ended with neither recorded


class StationPanel(Enum):
    MAX = "max"
    AFFORDABLE = "affordable"
    LOCKED = "locked_unaffordable"
    UNKNOWN = "unknown"


class BoostLevel(Enum):
    X48 = "x48"
    X480 = "x480"
    UNKNOWN = "unknown"


class State(Enum):
    FIND_RED_ICONS = auto()
    CLICK_RED_ICON = auto()
    CHECK_UNLOCK = auto()
    SEARCH_UPGRADE_STATION = auto()
    HOLD_UPGRADE_STATION = auto()
    UPGRADE_STATS = auto()
    OPEN_BOXES = auto()
    SCROLL = auto()
    CHECK_NEW_LEVEL = auto()
    TRANSITION_LEVEL = auto()
    WAIT_FOR_UNLOCK = auto()
    CONFIRM_RESTAURANT = auto()


# The New Level dialog has a red X of its own, and it looks exactly like the boot popup's. While one
# of these states owns the screen the popup-closing rule is hard-locked: no capture, no click.
X_LOCKED_STATES = frozenset(
    {State.CHECK_NEW_LEVEL, State.TRANSITION_LEVEL, State.WAIT_FOR_UNLOCK,
     State.CONFIRM_RESTAURANT}
)
