"""Factory and config validator for ``TaskConstraint`` manifold models."""

from __future__ import annotations

from typing import Any, Mapping

from systems.configuration_error import ConfigurationError
from .plane_surface import PlaneSurface
from .sink_surface import SinkSurface
from .sphere_surface import SphereSurface
from .task_constraint import TaskConstraint
from .upright_constraint import UprightConstraint

TASK_CONSTRAINT_REGISTRY: dict[str, type[TaskConstraint]] = {
    "plane": PlaneSurface,
    "sink": SinkSurface,
    "sphere": SphereSurface,
    "upright": UprightConstraint,
}


class TaskConstraintFactory:
    """Factory and config validator for task-constraint manifold models."""

    @staticmethod
    def names() -> tuple[str, ...]:
        return tuple(TASK_CONSTRAINT_REGISTRY.keys())

    @staticmethod
    def _constraint_class(constraint_type: str) -> type[TaskConstraint]:
        try:
            return TASK_CONSTRAINT_REGISTRY[constraint_type]
        except KeyError as exc:
            raise ConfigurationError(
                f"Unknown task constraint type '{constraint_type}'. "
                f"Available: {sorted(TASK_CONSTRAINT_REGISTRY.keys())}."
            ) from exc

    @classmethod
    def validate_config(cls, raw_config: Any) -> dict[str, Any]:
        if not isinstance(raw_config, Mapping):
            raise ConfigurationError(f"'surface' must be a mapping, got {type(raw_config).__name__}.")
        if "type" not in raw_config:
            raise ConfigurationError("'surface.type' is required.")
        constraint_type = raw_config["type"]
        if not isinstance(constraint_type, str):
            raise ConfigurationError("'surface.type' must be a string.")
        return cls._constraint_class(constraint_type).validate_config(raw_config)

    @classmethod
    def create(cls, constraint_config: Mapping[str, Any]) -> TaskConstraint:
        constraint_type = str(constraint_config["type"])
        return cls._constraint_class(constraint_type).from_config(constraint_config)
