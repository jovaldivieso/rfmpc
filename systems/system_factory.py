from __future__ import annotations

from typing import Any, Mapping

from systems.dynamics.point_mass_system import PointMassSystem
from systems.franka.franka_system import FrankaSystem
from systems.system_simulator import SystemSimulator

# The systems the config can choose (``system``)
SYSTEM_REGISTRY: dict[str, type[SystemSimulator]] = {
    "franka": FrankaSystem,
    "triple_integrator": PointMassSystem,
}


class SystemFactory:
    """Factory for simulator instances."""

    @staticmethod
    def names() -> tuple[str, ...]:
        return tuple(SYSTEM_REGISTRY.keys())

    @staticmethod
    def _system_class(system_name: str) -> type[SystemSimulator]:
        try:
            return SYSTEM_REGISTRY[system_name]
        except KeyError as exc:
            raise ValueError(f"Unknown system '{system_name}'. Available: {sorted(SYSTEM_REGISTRY.keys())}") from exc

    @classmethod
    def create(cls, system_name: str, config: Mapping[str, Any]) -> SystemSimulator:
        return cls._system_class(system_name)(config)

    @classmethod
    def config_keys(cls, system_name: str) -> set[str]:
        """The keys a config of the system may set."""
        return cls._system_class(system_name).config_keys()

    @classmethod
    def validate_config(cls, system_name: str, raw_config: Mapping[str, Any]) -> dict[str, Any]:
        """The normalized fields of the system in a raw config."""
        return cls._system_class(system_name).validate_config(raw_config)

