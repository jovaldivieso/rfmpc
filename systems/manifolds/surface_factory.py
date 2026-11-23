"""Factory and config validator for surface manifold models."""

from __future__ import annotations

from typing import Any, Mapping

from systems.configuration_error import ConfigurationError
from .plane_surface import PlaneSurface
from .sink_surface import SinkSurface
from .sphere_surface import SphereSurface
from .surface_model import SurfaceModel

SURFACE_REGISTRY: dict[str, type[SurfaceModel]] = {
    "plane": PlaneSurface,
    "sink": SinkSurface,
    "sphere": SphereSurface,
}


class SurfaceFactory:
    """Factory and config validator for surface manifold models."""

    @staticmethod
    def names() -> tuple[str, ...]:
        return tuple(SURFACE_REGISTRY.keys())

    @staticmethod
    def _surface_class(surface_type: str) -> type[SurfaceModel]:
        try:
            return SURFACE_REGISTRY[surface_type]
        except KeyError as exc:
            raise ConfigurationError(
                f"Unknown surface type '{surface_type}'. Available: {sorted(SURFACE_REGISTRY.keys())}."
            ) from exc

    @classmethod
    def validate_config(cls, raw_surface: Any) -> dict[str, Any]:
        if not isinstance(raw_surface, Mapping):
            raise ConfigurationError(f"'surface' must be a mapping, got {type(raw_surface).__name__}.")
        if "type" not in raw_surface:
            raise ConfigurationError("'surface.type' is required.")
        surface_type = raw_surface["type"]
        if not isinstance(surface_type, str):
            raise ConfigurationError("'surface.type' must be a string.")
        return cls._surface_class(surface_type).validate_config(raw_surface)

    @classmethod
    def create(cls, surface_config: Mapping[str, Any]) -> SurfaceModel:
        surface_type = str(surface_config["type"])
        return cls._surface_class(surface_type).from_config(surface_config)
