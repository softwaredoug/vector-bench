"""Environment overrides for workshop experiment hyperparameters."""

import os


def env_int(name: str, default: int, *, minimum: int = 1) -> int:
    """Read an integer setting and report invalid values by name."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer (got {raw!r})") from error
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum} (got {value})")
    return value
