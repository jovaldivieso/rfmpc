"""Framework-independent policy type variants and identifiers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PolicyVariant:
    """Orthogonal mathematical axes selecting a conditional flow policy variant."""

    use_manifold: bool
    use_safety_filter: bool


POLICY_VARIANTS: dict[str, PolicyVariant] = {
    "flow": PolicyVariant(use_manifold=False, use_safety_filter=False),
    "maniflow": PolicyVariant(use_manifold=True, use_safety_filter=False),
    "safeflow": PolicyVariant(use_manifold=False, use_safety_filter=True),
    "safemaniflow": PolicyVariant(use_manifold=True, use_safety_filter=True),
}

POLICY_TYPE_NAMES: tuple[str, ...] = tuple(POLICY_VARIANTS.keys())
