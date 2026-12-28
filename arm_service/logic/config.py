"""Reading a per-arm config file. A blank value is an error, never "no limit"."""

import math
import tomllib


class ConfigError(Exception):
    pass


def load_config(path) -> dict:
    with open(path, "rb") as file:
        return tomllib.load(file)


def require_number(config, section, key, maximum) -> float:
    """Return a number above 0 and up to maximum. Raise ConfigError otherwise."""
    value = config.get(section, {}).get(key, "")
    if value == "":
        raise ConfigError(f"[{section}] {key} is blank: refusing to power a motor without it")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"[{section}] {key} must be a number, got {value!r}")
    if not 0 < value <= maximum:
        raise ConfigError(f"[{section}] {key} must be above 0 and at most {maximum}, got {value}")
    return value
