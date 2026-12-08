"""Framework-independent policy type variants and identifiers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PolicyVariant:
    """Orthogonal mathematical axes selecting a conditional flow policy variant."""

    use_manifold: bool
    use_safety_filter: bool
    use_surface_projector: bool = False
    use_obstacle_manifold: bool = False


POLICY_VARIANTS: dict[str, PolicyVariant] = {
    "flow": PolicyVariant(use_manifold=False, use_safety_filter=False),
    "maniflow": PolicyVariant(use_manifold=True, use_safety_filter=False),
    "safeflow": PolicyVariant(use_manifold=False, use_safety_filter=True),
    "safemaniflow": PolicyVariant(use_manifold=True, use_safety_filter=True),
    "surfacesafeflow": PolicyVariant(use_manifold=False, use_safety_filter=True, use_surface_projector=True),
    "obstaclesafemaniflow": PolicyVariant(
        use_manifold=True,
        use_safety_filter=True,
        use_surface_projector=True,
        use_obstacle_manifold=True,
    ),
}

POLICY_TYPE_NAMES: tuple[str, ...] = tuple(POLICY_VARIANTS.keys())
