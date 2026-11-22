"""Typed configuration dataclass for ``TrajectoryProjector`` tracking weights and fallback budget."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

from systems.config_fields import read_float, read_int
from systems.configuration_error import ConfigurationError


@dataclass(frozen=True)
class ProjectionConfig:
    """The cost of ``TrajectoryProjector`` (the tracking of a chunk of positions, after SafeFlowMPC's safety filter,
    which weights the positions 1, the velocities and accelerations 1e-3 and the jerks 1e-4) and its fallback."""

    velocity_weight: float = 1e-3
    acceleration_weight: float = 1e-3
    jerk_weight: float = 1e-4
    # Weight of the soft rest at the end of the chunk, which keeps the problem feasible from a high speed
    terminal_velocity_weight: float = 10.0
    max_consecutive_fallbacks: int = 5

    def __post_init__(self) -> None:
        for name in ("velocity_weight", "acceleration_weight", "jerk_weight", "terminal_velocity_weight"):
            if getattr(self, name) <= 0:
                raise ConfigurationError(f"'{name}' must be positive.")
        if self.max_consecutive_fallbacks <= 0:
            raise ConfigurationError("'max_consecutive_fallbacks' must be positive.")

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> ProjectionConfig:
        """The settings of a (raw) config, under the keys ``projection_<field>`` (``terminal_velocity_weight`` and the
        fallback budget under their own names); keys it omits keep their defaults."""
        defaults = asdict(cls())
        values: dict[str, Any] = {}
        for name, default in defaults.items():
            key = cls.key(name)
            values[name] = read_int(config, key, default) if isinstance(default, int) else read_float(config, key, default)
        return cls(**values)

    @staticmethod
    def key(name: str) -> str:
        return name if name in ("terminal_velocity_weight", "max_consecutive_fallbacks") else f"projection_{name}"

    @classmethod
    def keys(cls) -> set[str]:
        return {cls.key(field.name) for field in fields(cls)}
