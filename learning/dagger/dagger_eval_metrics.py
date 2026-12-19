from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .episode_surface_stats import SurfaceEvalMetrics
from .evaluation_plant import PhysicsEvalMetrics


@dataclass(frozen=True)
class DaggerEvalMetrics:
    """Unified metrics snapshot for a collection or evaluation pass."""

    success_rate: float
    mean_steps: float
    min_steps: int
    max_steps: int
    num_episodes: int
    config_successes: int = 0
    config_num_episodes: int = 0
    random_successes: int = 0
    random_num_episodes: int = 0
    timeout_failures: int = 0
    solve_failures: int = 0
    collision_failures: int = 0
    cup_drop_failures: int = 0
    mean_inference_ms: float | None = None
    attempted_episodes: int = 0
    discarded_episodes: int = 0
    planner_failures: int = 0
    policy_solve_fallbacks: int = 0
    skipped_fallback_frames: int = 0
    truncated_episodes: int = 0
    expert_failure_causes: Mapping[str, int] = field(default_factory=dict)
    expert_statistics: Mapping[str, int] = field(default_factory=dict)
    surface: SurfaceEvalMetrics | None = None
    physics: PhysicsEvalMetrics | None = None

    @staticmethod
    def _percent(successes: int, episodes: int) -> float | None:
        return 100.0 * successes / episodes if episodes > 0 else None

    def to_dict(self) -> dict[str, Any]:
        """The evaluation part of a round's summary entry: success rate, steps, source split, and failure breakdown."""
        summary: dict[str, Any] = {
            "eval_success_rate": self.success_rate,
            "eval_mean_steps": self.mean_steps,
            "eval_min_steps": self.min_steps,
            "eval_max_steps": self.max_steps,
            "eval_num_episodes": self.num_episodes,
            "eval_success_by_source": {
                "config": {
                    "successes": self.config_successes,
                    "total": self.config_num_episodes,
                    "rate": self._percent(self.config_successes, self.config_num_episodes),
                },
                "random": {
                    "successes": self.random_successes,
                    "total": self.random_num_episodes,
                    "rate": self._percent(self.random_successes, self.random_num_episodes),
                },
            },
            "eval_failure_breakdown": {
                "timeout": self.timeout_failures,
                "solve_failure": self.solve_failures,
                "collision": self.collision_failures,
                "cup_drop": self.cup_drop_failures,
            },
            "eval_mean_inference_ms": self.mean_inference_ms,
        }
        if self.surface is not None:
            summary["eval_surface"] = self.surface.to_dict()
        if self.physics is not None:
            summary["eval_physics"] = self.physics.to_dict()
        return summary

    @classmethod
    def not_evaluated(cls) -> dict[str, Any]:
        """Empty evaluation summary dictionary matching ``to_dict()`` when evaluation is skipped."""
        return {
            "eval_success_rate": None,
            "eval_mean_steps": None,
            "eval_min_steps": None,
            "eval_max_steps": None,
            "eval_num_episodes": None,
            "eval_success_by_source": {
                "config": {"successes": 0, "total": 0, "rate": None},
                "random": {"successes": 0, "total": 0, "rate": None},
            },
            "eval_failure_breakdown": {
                "timeout": 0,
                "solve_failure": 0,
                "collision": 0,
                "cup_drop": 0,
            },
            "eval_mean_inference_ms": None,
        }

    def collection_summary(self) -> dict[str, Any]:
        """The collection part of a round's summary entry: collection counts and expert planner statistics."""
        summary: dict[str, Any] = {
            "aggregation_failures": {
                "attempted_episodes": self.attempted_episodes,
                "discarded_episodes": self.discarded_episodes,
                "truncated_episodes": self.truncated_episodes,
                "planner_failures": self.planner_failures,
                "policy_solve_fallbacks": self.policy_solve_fallbacks,
                "skipped_fallback_frames": self.skipped_fallback_frames,
            }
        }
        if self.expert_failure_causes:
            summary["aggregation_failures"]["expert_failure_causes"] = dict(self.expert_failure_causes)
        if self.expert_statistics:
            summary["expert_statistics"] = dict(self.expert_statistics)
        return summary
