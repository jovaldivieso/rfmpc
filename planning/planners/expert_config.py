"""Typed configuration dataclass for expert path planning and timing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

from systems.config_fields import read_float, read_int
from systems.configuration_error import ConfigurationError


@dataclass(frozen=True)
class ExpertConfig:
    """The expert configuration: a collision-free geometric path timed by 3rd-order jerk-limited trajectory
    generation (``planning/timing/timed_path.py``), whose positions ahead of the arm are the tracking reference.

    The field names are the YAML keys (and the keys of the validated config).
    """

    # The expert's name, a key of planning.planner_factory.PLANNER_REGISTRY (``validate_system_config`` checks it)
    expert: str = "ompl_casadi"
    # Rows of positions the expert plans (at least the policy's ``prediction_horizon``)
    horizon: int = 20
    ompl_timeout: float = 5.0  # [s] per RRT-Connect solve
    # RRT-Connect paths planned per path; the one along which the end effector travels the shortest is kept
    ompl_candidates: int = 1
    ompl_seed: int = 0
    # Distance [rad] from the timed path at which a new path is planned from where the arm is (the learner drove it away)
    replan_distance: float = 0.5
    # Path length [rad] ahead of the arm's progress searched for the point of the path nearest to it
    progress_window: float = 1.5
    # The fractions of the velocity, acceleration, and jerk limits the path is timed within
    path_velocity_scale: float = 0.8
    path_acceleration_scale: float = 0.7
    path_jerk_scale: float = 0.8
    # How far [rad] the timed path may cut the corner of a waypoint of the polyline path (the C² blend)
    path_max_deviation: float = 0.05

    def __post_init__(self) -> None:
        if self.horizon <= 0:
            raise ConfigurationError("'horizon' must be positive.")
        if self.ompl_candidates < 1:
            raise ConfigurationError("'ompl_candidates' must be at least 1.")
        for name in ("ompl_timeout", "replan_distance", "progress_window", "path_max_deviation"):
            if getattr(self, name) <= 0:
                raise ConfigurationError(f"'{name}' must be positive.")
        for name in ("path_velocity_scale", "path_acceleration_scale", "path_jerk_scale"):
            if not 0 < getattr(self, name) <= 1:
                raise ConfigurationError(f"'{name}' must be in (0, 1].")

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> ExpertConfig:
        """The settings of a (raw) config; keys it omits keep their defaults, wrong types and values are rejected."""
        defaults = asdict(cls())
        values: dict[str, Any] = {}
        for name, default in defaults.items():
            if isinstance(default, str):
                values[name] = str(config.get(name, default))
            elif isinstance(default, int):
                values[name] = read_int(config, name, default)
            else:
                values[name] = read_float(config, name, default)
        return cls(**values)

    @classmethod
    def keys(cls) -> set[str]:
        return {field.name for field in fields(cls)}
