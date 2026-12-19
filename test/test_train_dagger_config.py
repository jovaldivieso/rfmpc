from __future__ import annotations

import contextlib
import copy
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from planning.config import load_and_validate_system_config
from systems.franka.franka_system import FrankaSystem
from learning.dagger.dataset_coverage import CoverageMetrics
from learning.dagger.dagger_eval_metrics import DaggerEvalMetrics
from learning.dagger.dagger_trainer import MIN_LEARNING_RATE, WEIGHT_DECAY
from learning.dagger.dataset_repository import DatasetRepository, validate_resumable_dataset_schema
from learning.dagger.round_summary import RoundTiming
from learning.data_utils import build_dataset_features
from learning.flow.flow_config import FlowConfig
from learning.flow.flow_training_preparer import FlowTrainingPreparer
from learning.flow.pooled_pairs import PooledPairs
from learning.flow.safe_source import PATH_SEGMENTS
from learning.flow.unet_config import UnetConfig
from learning.action_policy import PreparedTrainingData
from learning.flow.flow_policy import FlowPolicy
from learning.policy_factory import PolicyFactory
from learning.policy_spec import PolicySpec
from learning.flow.safe_flow_mpc_policy import SafeFlowMPCPolicy
from learning.train_dagger import DaggerConfig, DaggerTrainer, resolve_dataset_mode

EXPERT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "scripts", "config", "franka_config.yaml")
SURFACE_EXPERT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "scripts", "config", "franka_sphere_wipe_config.yaml")


def _minimal_dagger_config(**overrides: object) -> DaggerConfig:
    """Build a DaggerConfig with every required field filled by an inert placeholder.

    start_with_aggregation=True skips the on-disk dataset_root existence check, so
    none of these values need to point at anything real -- only the fields under
    test (round_seeds / restart_round_seed / dagger_iterations here) matter.
    """
    defaults: dict[str, object] = dict(
        experiment_config={},
        repo_id="test/repo",
        dataset_root=Path("unused"),
        start_with_aggregation=True,
        dagger_iterations=3,
        trajectories_per_iteration=[10],
        steps_per_trajectory=50,
        action_noise_std=0.0,
        expert_beta_per_iteration=[0.8],
        target_epochs_per_round=[10.0],
        eval_episodes=0,
        eval_steps=None,
        eval_seed_start=0,
        eval_action_noise_std=0.0,
        batch_size=64,
        learning_rate=1e-3,
        prediction_horizon=6,
        execution_horizon=2,
        history_length=FlowConfig().history_length,
        policy_type="flow",
        policy_params={"unet_dim": 8, "unet_dim_mults": (1, 2), "num_inference_steps": FlowConfig().num_inference_steps},
        checkpoint_dir=Path("unused"),
        seed=0,
        max_train_steps=None,
    )
    defaults.update(overrides)
    return DaggerConfig(**defaults)


class DaggerConfigRoundSeedsTests(unittest.TestCase):
    def test_round_seeds_matching_dagger_iterations_is_accepted(self) -> None:
        cfg = _minimal_dagger_config(dagger_iterations=3, round_seeds=[0, 0, 1])
        self.assertEqual(cfg.round_seeds, [0, 0, 1])

    def test_round_seeds_length_mismatch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _minimal_dagger_config(dagger_iterations=3, round_seeds=[0, 1])

    def test_round_seeds_and_restart_default_to_unset(self) -> None:
        cfg = _minimal_dagger_config()
        self.assertIsNone(cfg.round_seeds)
        self.assertFalse(cfg.restart_round_seed)


class DaggerConfigExpertBetaPerIterationTests(unittest.TestCase):
    def test_single_or_matching_length_beta_list_is_accepted(self) -> None:
        cfg_single = _minimal_dagger_config(dagger_iterations=3, expert_beta_per_iteration=[0.9])
        self.assertEqual(cfg_single.expert_beta_per_iteration, [0.9, 0.9, 0.9])
        cfg_multi = _minimal_dagger_config(dagger_iterations=3, expert_beta_per_iteration=[0.9, 0.6, 0.3])
        self.assertEqual(cfg_multi.expert_beta_per_iteration, [0.9, 0.6, 0.3])

    def test_mismatched_length_or_out_of_range_beta_is_rejected(self) -> None:
        for bad_betas in ([], [0.9, 0.6], [-0.1], [1.1], [0.9, 1.2, 0.3]):
            with self.subTest(bad_betas=bad_betas):
                with self.assertRaises(ValueError):
                    _minimal_dagger_config(dagger_iterations=3, expert_beta_per_iteration=bad_betas)


class DaggerConfigEvalToleranceOverridesTests(unittest.TestCase):
    def test_defaults_to_none_and_is_independent_of_tolerance_overrides(self) -> None:
        cfg = _minimal_dagger_config(tolerance_overrides={"pos_tol": 0.1})
        self.assertIsNone(cfg.eval_tolerance_overrides)
        self.assertEqual(cfg.tolerance_overrides, {"pos_tol": 0.1})

    def test_can_differ_from_tolerance_overrides(self) -> None:
        cfg = _minimal_dagger_config(
            tolerance_overrides={"pos_tol": 0.1},
            eval_tolerance_overrides={"pos_tol": 0.2, "vel_tol": 0.05},
        )
        self.assertEqual(cfg.tolerance_overrides, {"pos_tol": 0.1})
        self.assertEqual(cfg.eval_tolerance_overrides, {"pos_tol": 0.2, "vel_tol": 0.05})

    def test_non_positive_values_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _minimal_dagger_config(eval_tolerance_overrides={"pos_tol": 0.0})
        with self.assertRaises(ValueError):
            _minimal_dagger_config(eval_tolerance_overrides={"pos_tol": -0.1})


class DaggerConfigPerRoundExpansionTests(unittest.TestCase):
    """The per-round lists are expanded by DaggerConfig itself: one value is repeated for every round."""

    def test_length_one_lists_are_repeated_for_every_round(self) -> None:
        cfg = _minimal_dagger_config(dagger_iterations=3, round_seeds=[5], training_curriculum=["config"])

        self.assertEqual(cfg.trajectories_per_iteration, [10, 10, 10])
        self.assertEqual(cfg.target_epochs_per_round, [10.0, 10.0, 10.0])
        self.assertEqual(cfg.expert_beta_per_iteration, [0.8, 0.8, 0.8])
        self.assertEqual(cfg.round_seeds, [5, 5, 5])
        self.assertEqual(cfg.training_curriculum, ["config", "config", "config"])

    def test_exact_length_lists_are_preserved(self) -> None:
        cfg = _minimal_dagger_config(
            dagger_iterations=3, expert_beta_per_iteration=[0.9, 0.6, 0.3], round_seeds=[0, 0, 1],
            trajectories_per_iteration=[4, 5, 6], target_epochs_per_round=[1.0, 2.0, 3.0],
        )

        self.assertEqual(cfg.expert_beta_per_iteration, [0.9, 0.6, 0.3])
        self.assertEqual(cfg.round_seeds, [0, 0, 1])
        self.assertEqual((cfg.trajectories_per_iteration, cfg.target_epochs_per_round), ([4, 5, 6], [1.0, 2.0, 3.0]))

    def test_a_list_of_another_length_is_rejected_whichever_it_is(self) -> None:
        for name, value in (
            ("trajectories_per_iteration", [1, 2]),
            ("expert_beta_per_iteration", [0.5, 0.5]),
            ("target_epochs_per_round", [1.0, 2.0]),
            ("round_seeds", [0, 1]),
            ("training_curriculum", ["random", "config"]),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                _minimal_dagger_config(dagger_iterations=3, **{name: value})

    def test_omitted_round_seeds_and_curriculum_stay_none(self) -> None:
        cfg = _minimal_dagger_config(dagger_iterations=3)
        self.assertIsNone(cfg.round_seeds)
        self.assertIsNone(cfg.training_curriculum)

    def test_the_trainer_has_no_schedule_expansion_of_its_own(self) -> None:
        self.assertFalse(hasattr(DaggerTrainer, "schedules"))
        self.assertFalse(hasattr(DaggerTrainer, "persist_round_summary"))


class DaggerConfigCurriculumTests(unittest.TestCase):
    def test_a_curriculum_entry_is_random_or_config(self) -> None:
        cfg = _minimal_dagger_config(dagger_iterations=2, training_curriculum=["random", "config"])
        self.assertEqual(cfg.training_curriculum, ["random", "config"])

    def test_any_other_curriculum_entry_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "'training_curriculum' entries"):
            _minimal_dagger_config(dagger_iterations=2, training_curriculum=["random", "table"])


class DaggerEvalMetricsSummaryTests(unittest.TestCase):
    """DaggerEvalMetrics structures its own entry of training_summary.yaml."""

    def _metrics(self, **overrides) -> DaggerEvalMetrics:
        fields = dict(
            success_rate=0.5, mean_steps=40.0, min_steps=20, max_steps=60, num_episodes=4,
            config_successes=1, config_num_episodes=2, random_successes=1, random_num_episodes=2,
            timeout_failures=1, solve_failures=0, collision_failures=1, mean_inference_ms=12.5,
        )
        return DaggerEvalMetrics(**{**fields, **overrides})

    def test_to_dict_is_the_evaluation_part_of_the_entry(self) -> None:
        self.assertEqual(
            self._metrics().to_dict(),
            {
                "eval_success_rate": 0.5, "eval_mean_steps": 40.0, "eval_min_steps": 20, "eval_max_steps": 60,
                "eval_num_episodes": 4,
                "eval_success_by_source": {
                    "config": {"successes": 1, "total": 2, "rate": 50.0},
                    "random": {"successes": 1, "total": 2, "rate": 50.0},
                },
                "eval_failure_breakdown": {"timeout": 1, "solve_failure": 0, "collision": 1, "cup_drop": 0},
                "eval_mean_inference_ms": 12.5,
            },
        )

    def test_to_dict_serializes_eval_physics_and_cup_metrics(self) -> None:
        from learning.dagger.evaluation_plant import PhysicsEvalMetrics

        physics = PhysicsEvalMetrics(
            mean_rms_tracking_error_rad=0.001,
            max_tracking_error_rad=0.004,
            peak_torque_utilization=0.52,
            physical_collision_episodes=1,
            has_cup=True,
            cup_intact_episodes=3,
            cup_dropped_episodes=1,
            mean_max_cup_slip_mm=2.5,
            worst_cup_slip_mm=65.0,
            mean_max_cup_tilt_deg=3.0,
            worst_cup_tilt_deg=42.0,
        )
        d = self._metrics(cup_drop_failures=1, physics=physics).to_dict()
        self.assertEqual(d["eval_failure_breakdown"]["cup_drop"], 1)
        self.assertEqual(d["eval_physics"]["physical_collision_episodes"], 1)
        self.assertEqual(d["eval_physics"]["cup_intact_episodes"], 3)
        self.assertEqual(d["eval_physics"]["cup_dropped_episodes"], 1)
        self.assertAlmostEqual(d["eval_physics"]["worst_cup_tilt_deg"], 42.0)

    def test_a_source_with_no_episodes_has_no_rate(self) -> None:
        by_source = self._metrics(config_successes=0, config_num_episodes=0).to_dict()["eval_success_by_source"]
        self.assertEqual(by_source["config"], {"successes": 0, "total": 0, "rate": None})

    def test_a_round_that_was_not_evaluated_has_the_same_keys_without_rates_and_with_zero_counts(self) -> None:
        empty = DaggerEvalMetrics.not_evaluated()

        self.assertEqual(set(empty), set(self._metrics().to_dict()))
        self.assertIsNone(empty["eval_success_rate"])
        self.assertEqual(
            empty["eval_failure_breakdown"], {"timeout": 0, "solve_failure": 0, "collision": 0, "cup_drop": 0}
        )
        self.assertEqual(empty["eval_success_by_source"]["random"], {"successes": 0, "total": 0, "rate": None})

    def test_metrics_serialization_config_validation_and_atomic_persistence(self) -> None:
        from learning.dagger.checkpoint_store import CheckpointStore
        from learning.dagger.rollout_pool import RolloutPool
        from learning.dagger.round_summary import append_round_summary

        metrics = self._metrics(
            config_successes=1,
            config_num_episodes=2,
            random_successes=3,
            random_num_episodes=4,
            timeout_failures=1,
            solve_failures=2,
            collision_failures=3,
            attempted_episodes=7,
            discarded_episodes=1,
        )
        serialized = metrics.to_dict()
        self.assertEqual(serialized["eval_num_episodes"], metrics.num_episodes)
        self.assertEqual(serialized["eval_success_by_source"]["random"]["successes"], 3)
        self.assertEqual(serialized["eval_failure_breakdown"]["solve_failure"], 2)
        self.assertEqual(metrics.collection_summary()["aggregation_failures"]["discarded_episodes"], 1)
        self.assertIsNotNone(RolloutPool)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cfg = _minimal_dagger_config(dataset_root=root, checkpoint_dir=root / "ckpt", dagger_iterations=1)
            self.assertEqual(cfg.dagger_iterations, 1)

            store = CheckpointStore(root / "ckpt")
            latest, iter_path = store.save(0, {"iteration": 0, "weights": torch.zeros(2)})
            self.assertTrue(latest.is_file() and iter_path.is_file())
            self.assertFalse(any(".tmp." in p.name for p in (root / "ckpt").iterdir()))

            summary_path = root / "ckpt" / "training_summary.yaml"
            append_round_summary(summary_path, 0, 0.25, metrics)
            self.assertTrue(summary_path.is_file())
            self.assertFalse(any(".tmp." in p.name for p in (root / "ckpt").iterdir()))

            with self.assertRaises(RuntimeError):
                RolloutPool(None, None, 1, 1).map([0])  # type: ignore[arg-type]

    def test_the_collection_summary_has_the_failures_and_the_expert_statistics_when_there_are_any(self) -> None:
        collected = self._metrics(
            attempted_episodes=12, discarded_episodes=2, truncated_episodes=3, planner_failures=5,
            policy_solve_fallbacks=1, expert_statistics={"ompl_paths": 10},
        )

        self.assertEqual(
            collected.collection_summary(),
            {
                "aggregation_failures": {
                    "attempted_episodes": 12, "discarded_episodes": 2, "truncated_episodes": 3, "planner_failures": 5,
                    "policy_solve_fallbacks": 1, "skipped_fallback_frames": 0,
                },
                "expert_statistics": {"ompl_paths": 10},
            },
        )
        self.assertNotIn("expert_statistics", self._metrics().collection_summary())

    def test_the_collection_summary_counts_the_expert_failures_by_cause(self) -> None:
        collected = self._metrics(expert_failure_causes={"slack too large": 2, "solver failed": 1})

        self.assertEqual(
            collected.collection_summary()["aggregation_failures"]["expert_failure_causes"],
            {"slack too large": 2, "solver failed": 1},
        )
        self.assertNotIn("expert_failure_causes", self._metrics().collection_summary()["aggregation_failures"])


class DaggerTrainerSummaryYamlTests(unittest.TestCase):
    def test_save_summary_yaml_persists_round_statistics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_dir = Path(tmpdir)
            cfg = _minimal_dagger_config(checkpoint_dir=checkpoint_dir)
            trainer = DaggerTrainer(cfg)
            metrics = trainer.__class__.__module__
            del metrics

            from learning.dagger.dagger_eval_metrics import DaggerEvalMetrics

            eval_metrics = DaggerEvalMetrics(
                success_rate=0.7,
                mean_steps=42.5,
                min_steps=10,
                max_steps=80,
                num_episodes=20,
                config_successes=3,
                config_num_episodes=4,
                random_successes=11,
                random_num_episodes=16,
                timeout_failures=4,
                solve_failures=1,
            )
            trainer.save_round_summary(
                round_index=2,
                train_loss=0.33,
                eval_metrics=eval_metrics,
                latest_checkpoint=checkpoint_dir / "dagger_checkpoint.pt",
                iteration_checkpoint=checkpoint_dir / "dagger_iter_002.pt",
            )
            for round_index, (attempts, discarded, truncated, planner_failures, fallbacks) in (
                (3, (12, 2, 4, 6, 5)), (4, (9, 1, 0, 1, 0))
            ):
                trainer.save_round_summary(
                    round_index=round_index,
                    train_loss=0.3,
                    eval_metrics=eval_metrics,
                    aggregation_metrics=DaggerEvalMetrics(
                        success_rate=0.8, mean_steps=50.0, min_steps=5, max_steps=90, num_episodes=10,
                        attempted_episodes=attempts, discarded_episodes=discarded, truncated_episodes=truncated,
                        planner_failures=planner_failures, policy_solve_fallbacks=fallbacks,
                    ),
                )
            summary_path = checkpoint_dir / "training_summary.yaml"
            self.assertTrue(summary_path.exists())
            summary = yaml.safe_load(summary_path.read_text())
            self.assertEqual(summary["rounds"][0]["round"], 2)
            self.assertEqual(summary["rounds"][0]["eval_success_rate"], 0.7)
            self.assertEqual(summary["rounds"][0]["eval_failure_breakdown"]["timeout"], 4)
            self.assertEqual(summary["best_round"], 2)
            self.assertEqual(summary["best_success_rate"], 0.7)
            self.assertNotIn("aggregation_failures", summary["rounds"][0])
            self.assertEqual(
                summary["rounds"][1]["aggregation_failures"],
                {
                    "attempted_episodes": 12, "discarded_episodes": 2, "truncated_episodes": 4, "planner_failures": 6,
                    "policy_solve_fallbacks": 5, "skipped_fallback_frames": 0,
                },
            )
            self.assertEqual(
                summary["total_aggregation_failures"],
                {
                    "attempted_episodes": 21, "discarded_episodes": 3, "truncated_episodes": 4, "planner_failures": 7,
                    "policy_solve_fallbacks": 5, "skipped_fallback_frames": 0,
                },
            )
            # a run whose expert keeps no statistics reports none
            self.assertNotIn("expert_statistics", summary["rounds"][1])
            self.assertNotIn("total_expert_statistics", summary)

    def test_the_summary_of_a_round_reports_the_evaluation_of_the_trained_policy_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            trainer = DaggerTrainer(_minimal_dagger_config(checkpoint_dir=Path(directory)))
            flow = DaggerEvalMetrics(success_rate=0.1, mean_steps=80.0, min_steps=4, max_steps=100, num_episodes=10, timeout_failures=9)
            trainer.save_round_summary(round_index=0, train_loss=0.3, eval_metrics=flow)

            summary = yaml.safe_load((Path(directory) / "training_summary.yaml").read_text())

        self.assertEqual(summary["rounds"][0]["eval_success_rate"], 0.1)
        self.assertNotIn("safeflow_eval", summary["rounds"][0])
        self.assertEqual(summary["best_success_rate"], 0.1)

    def test_the_wall_time_of_the_phases_of_a_round_is_reported_when_it_is_known(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            trainer = DaggerTrainer(_minimal_dagger_config(checkpoint_dir=Path(directory)))
            timing = RoundTiming(collection=612.34, total=2581.06)
            timing.add_training(1000.0)
            timing.add_training(304.26)
            timing.add_evaluation("flow", 40.12)
            timing.add_evaluation("safeflow", 301.7)
            trainer.save_round_summary(round_index=1, train_loss=0.3, eval_metrics=None, timing=timing)
            trainer.save_round_summary(round_index=2, train_loss=0.3, eval_metrics=None)

            summary = yaml.safe_load((Path(directory) / "training_summary.yaml").read_text())

        self.assertEqual(
            summary["rounds"][0]["timing_seconds"],
            {
                "collection": 612.3, "training": 1304.3, "evaluation": {"flow": 40.1, "safeflow": 301.7}, "total": 2581.1,
            },
        )
        self.assertNotIn("timing_seconds", summary["rounds"][1])
        self.assertEqual(RoundTiming(total=3.0).to_dict(), {"total": 3.0})  # a phase that did not run is left out

    def test_the_coverage_of_the_evaluation_starts_is_reported_when_it_is_known(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            trainer = DaggerTrainer(_minimal_dagger_config(checkpoint_dir=Path(directory)))
            coverage = CoverageMetrics(2.12345, 5.0, 0.25, 50)
            timing = RoundTiming(coverage=61.26)
            trainer.save_round_summary(round_index=1, train_loss=0.3, eval_metrics=None, coverage=coverage, timing=timing)
            trainer.save_round_summary(round_index=2, train_loss=0.3, eval_metrics=None)

            summary = yaml.safe_load((Path(directory) / "training_summary.yaml").read_text())

        self.assertEqual(
            summary["rounds"][0]["coverage"],
            {"median": 2.123, "p90": 5.0, "far_fraction": 0.25, "num_queries": 50},
        )
        self.assertEqual(summary["rounds"][0]["timing_seconds"], {"coverage": 61.3})
        self.assertNotIn("coverage", summary["rounds"][1])

    def test_the_experts_statistics_are_reported_per_round_and_in_total(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            trainer = DaggerTrainer(_minimal_dagger_config(checkpoint_dir=Path(directory)))
            for round_index, statistics in ((1, {"ompl_paths": 10, "ompl_replans": 0}), (2, {"ompl_paths": 14, "ompl_replans": 4})):
                trainer.save_round_summary(
                    round_index=round_index,
                    train_loss=0.3,
                    eval_metrics=None,
                    aggregation_metrics=DaggerEvalMetrics(
                        success_rate=0.8, mean_steps=50.0, min_steps=5, max_steps=90, num_episodes=10,
                        expert_statistics=statistics,
                    ),
                )

            summary = yaml.safe_load((Path(directory) / "training_summary.yaml").read_text())

        self.assertEqual(summary["rounds"][1]["expert_statistics"], {"ompl_paths": 14, "ompl_replans": 4})
        self.assertEqual(summary["total_expert_statistics"], {"ompl_paths": 24, "ompl_replans": 4})


class DaggerTrainerRuntimeConfigOverridesTests(unittest.TestCase):
    """_apply_runtime_config_overrides injects the training config's convergence
    tolerances into the (already validated) expert config and validates the result again.
    """

    def setUp(self) -> None:
        self.expert_config = load_and_validate_system_config(EXPERT_CONFIG_PATH)

    def test_tolerances_are_injected(self) -> None:
        trainer = DaggerTrainer(
            _minimal_dagger_config(tolerance_overrides={"pos_tol": 0.01})
        )

        config = trainer._apply_runtime_config_overrides(copy.deepcopy(self.expert_config))

        self.assertEqual(config["pos_tol"], 0.01)
        # Not overridden: stays whatever the expert config says.
        self.assertEqual(config["vel_tol"], self.expert_config["vel_tol"])

    def test_explicit_tolerance_overrides_take_precedence_over_the_collection_ones(self) -> None:
        # evaluate_current_policy passes cfg.eval_tolerance_overrides here, so eval can
        # use a more relaxed pass/fail standard than collection/training does.
        trainer = DaggerTrainer(
            _minimal_dagger_config(
                tolerance_overrides={"pos_tol": 0.01},
                eval_tolerance_overrides={"pos_tol": 0.02},
            )
        )

        collection_config = trainer._apply_runtime_config_overrides(copy.deepcopy(self.expert_config))
        eval_config = trainer._apply_runtime_config_overrides(
            copy.deepcopy(self.expert_config), tolerance_overrides=trainer.cfg.eval_tolerance_overrides
        )

        self.assertEqual(collection_config["pos_tol"], 0.01)
        self.assertEqual(eval_config["pos_tol"], 0.02)

    def test_without_overrides_the_validated_config_is_unchanged(self) -> None:
        trainer = DaggerTrainer(_minimal_dagger_config())
        config = trainer._apply_runtime_config_overrides(copy.deepcopy(self.expert_config))
        self.assertEqual(config, self.expert_config)


class ResumableDatasetSchemaTests(unittest.TestCase):
    """A dataset being resumed must carry exactly the arm's current
    observation schema, or DAgger collection fails fast instead of mixing
    layouts.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.features = build_dataset_features(FrankaSystem(load_and_validate_system_config(EXPERT_CONFIG_PATH)), 16, 10)

    def test_matching_schema_is_accepted(self) -> None:
        validate_resumable_dataset_schema(copy.deepcopy(self.features), self.features)

    def test_a_different_feature_shape_is_rejected(self) -> None:
        existing = copy.deepcopy(self.features)
        existing["observation.state"]["shape"] = (self.features["observation.state"]["shape"][0] + 1,)
        with self.assertRaises(ValueError):
            validate_resumable_dataset_schema(existing, self.features)

    def test_a_dataset_of_another_history_length_is_rejected(self) -> None:
        simulator = FrankaSystem(load_and_validate_system_config(EXPERT_CONFIG_PATH))
        with self.assertRaises(ValueError):
            validate_resumable_dataset_schema(build_dataset_features(simulator, 16, 4), self.features)

    def test_the_schema_has_the_three_observations_and_the_flattened_positions_plan(self) -> None:
        self.assertEqual(
            list(self.features), ["observation.environment_state", "observation.state", "observation.history", "action"]
        )
        self.assertEqual(self.features["observation.history"]["shape"], (10 * 7,))
        self.assertEqual(self.features["action"]["shape"], (16 * 7,))

    def test_a_missing_feature_is_rejected(self) -> None:
        existing = copy.deepcopy(self.features)
        del existing["observation.environment_state"]
        with self.assertRaises(ValueError):
            validate_resumable_dataset_schema(existing, self.features)


class DaggerTrainerSetupAndCheckpointTests(unittest.TestCase):
    """setup() builds the arm simulator and sizes the policy from its dataset
    schema (cond_dim = environment_state + history, action_dim = the joints);
    save_checkpoints() writes the metadata checkpoint scripts/evaluate_policy.py
    rebuilds a policy from (it loads it with weights_only=True).
    """

    UNET = UnetConfig(dim=8, dim_mults=(1, 2))
    PREDICTION_HORIZON = 6
    NUM_INFERENCE_STEPS = 2
    HISTORY_LENGTH = 3
    EXECUTION_HORIZON = 2
    COND_DIM = 81 + 3 * 7  # goal in the TCP frame and sphere centers, last positions

    def _expert_config(self, policy_type: str = "flow") -> dict:
        path = SURFACE_EXPERT_CONFIG_PATH if policy_type in ("surfacesafeflow", "maniflow", "obstaclemaniflow") else EXPERT_CONFIG_PATH
        return load_and_validate_system_config(path)

    def _setup_trainer(self, policy_type: str, **overrides: object) -> DaggerTrainer:
        # setup() seeds the process-wide RNGs and turns on deterministic algorithms (warn only).
        self.addCleanup(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        tmpdir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        trainer = DaggerTrainer(
            _minimal_dagger_config(
                **{
                    "experiment_config": self._expert_config(policy_type),
                    "dataset_root": tmpdir / "dataset",
                    "checkpoint_dir": tmpdir / "checkpoints",
                    "prediction_horizon": self.PREDICTION_HORIZON,
                    "execution_horizon": self.EXECUTION_HORIZON,
                    "history_length": self.HISTORY_LENGTH,
                    "policy_type": policy_type,
                    "policy_params": {
                        "unet_dim": self.UNET.dim,
                        "unet_dim_mults": tuple(self.UNET.dim_mults),
                        "num_inference_steps": self.NUM_INFERENCE_STEPS,
                    },
                    **overrides,
                }
            )
        )
        # Keeps the test on the CPU whatever accelerator the host has.
        with (
            mock.patch("torch.cuda.is_available", return_value=False),
            mock.patch("torch.backends.mps.is_available", return_value=False),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            trainer.setup()
        return trainer

    def test_setup_sizes_a_flow_policy_from_the_dataset_schema(self) -> None:
        trainer = self._setup_trainer("flow")

        self.assertIsInstance(trainer.simulator, FrankaSystem)
        self.assertEqual((trainer.cond_dim, trainer.action_dim), (self.COND_DIM, 7))
        self.assertEqual(trainer.prediction_horizon, self.PREDICTION_HORIZON)
        self.assertEqual(
            trainer.obs_feature_names, ["observation.environment_state", "observation.state", "observation.history"]
        )
        self.assertIsInstance(trainer.policy, FlowPolicy)
        velocity_net = trainer.policy.velocity_net
        self.assertEqual((velocity_net.obs_cond_dim, velocity_net.position_dim), (self.COND_DIM, 7))
        self.assertEqual(trainer.policy.history_length, self.HISTORY_LENGTH)
        self.assertEqual(trainer.policy.execution_horizon, self.EXECUTION_HORIZON)
        self.assertEqual(velocity_net.prediction_horizon, self.PREDICTION_HORIZON)
        self.assertEqual(velocity_net.num_inference_steps, self.NUM_INFERENCE_STEPS)
        # The chunk is positions, scaled by half the range of their joints
        torch.testing.assert_close(velocity_net.position_scale, torch.as_tensor(trainer.simulator.position_scale, dtype=torch.float32))
        self.assertIsNotNone(trainer.ema)

    def test_each_round_decays_the_learning_rate_by_a_cosine_over_twice_its_steps(self) -> None:
        trainer = self._setup_trainer("flow")
        self.assertIsInstance(trainer.optimizer, torch.optim.AdamW)
        self.assertEqual(trainer.optimizer.defaults["weight_decay"], WEIGHT_DECAY)
        batch = self._batch(2, torch.zeros)
        base = trainer.cfg.learning_rate

        for _ in range(2):  # the second round starts from the base rate again
            with contextlib.redirect_stdout(io.StringIO()):
                trainer.train_policy_steps([batch], 4)
            # half a cosine period (4 of 8 steps) leaves half the rate above the floor
            self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], (base + MIN_LEARNING_RATE) / 2, delta=1e-9)

    def test_the_training_steps_hand_the_paths_of_the_batches_to_the_loss(self) -> None:
        trainer = self._setup_trainer("flow")
        paths = torch.randn(4, PATH_SEGMENTS + 1, self.PREDICTION_HORIZON, 7)
        batch = self._batch(4, torch.randn, paths)

        with mock.patch.object(trainer.policy, "compute_loss", wraps=trainer.policy.compute_loss) as compute_loss, \
                contextlib.redirect_stdout(io.StringIO()):
            loss = trainer.train_policy_steps([batch], 2)

        self.assertTrue(np.isfinite(loss))
        self.assertEqual(compute_loss.call_count, 2)
        self.assertIs(compute_loss.call_args.args[2], batch[2])

    def test_rollouts_use_a_cpu_copy_of_the_policy_that_holds_the_averaged_weights(self) -> None:
        for policy_type in ("flow", "surfacesafeflow"):
            with self.subTest(policy_type=policy_type):
                trainer = self._setup_trainer(policy_type)
                self.assertIsNot(trainer.rollout_policy, trainer.policy)
                with torch.no_grad():
                    for parameter in trainer.policy.network.parameters():
                        parameter.add_(1.0)  # the training weights move on, the averaged ones do not
                trainer.ema.shadow = {name: tensor + 0.5 for name, tensor in trainer.ema.shadow.items()}

                trainer._sync_rollout_policy()

                expected = trainer.ema.state_dict()
                for name, value in trainer.rollout_policy.network.state_dict().items():
                    self.assertEqual(value.device.type, "cpu")
                    torch.testing.assert_close(value, expected[name].cpu())

    def _batch(
        self, size: int, fill, paths: torch.Tensor | None = None
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor] | None]:
        """An (observations, positions, extras) batch as the dataset loader yields it."""
        observations = {
            "observation.environment_state": fill(size, 81),
            "observation.state": fill(size, 21),
            "observation.history": fill(size, self.HISTORY_LENGTH * 7),
        }
        extras = None if paths is None else {"paths": paths}
        return observations, fill(size, self.PREDICTION_HORIZON, 7), extras

    def _saved_checkpoint(self) -> tuple[DaggerTrainer, Path]:
        """A trainer that has taken optimizer steps, and the checkpoint it saved."""
        trainer = self._setup_trainer("flow")
        batch = self._batch(4, torch.randn)
        with contextlib.redirect_stdout(io.StringIO()):
            trainer.train_policy_steps([batch], 3)
            trainer.save_checkpoints(training_round=2)
        return trainer, trainer.cfg.checkpoint_dir / "dagger_iter_002.pt"

    def test_a_run_can_start_from_the_weights_the_averages_and_the_optimizer_of_a_checkpoint(self) -> None:
        saved, path = self._saved_checkpoint()

        resumed = self._setup_trainer("flow", init_checkpoint=path)

        for name, value in saved.policy.network.state_dict().items():
            torch.testing.assert_close(resumed.policy.network.state_dict()[name], value)
            torch.testing.assert_close(resumed.ema.state_dict()[name], saved.ema.state_dict()[name])
        self.assertEqual(resumed.optimizer.state_dict()["state"].keys(), saved.optimizer.state_dict()["state"].keys())
        self.assertGreater(len(resumed.optimizer.state_dict()["state"]), 0)

    def test_a_safeflow_run_can_start_from_the_weights_of_a_flow_checkpoint(self) -> None:
        saved, path = self._saved_checkpoint()

        resumed = self._setup_trainer("surfacesafeflow", init_checkpoint=path)

        for name, value in saved.policy.network.state_dict().items():
            torch.testing.assert_close(resumed.policy.network.state_dict()[name], value)
            torch.testing.assert_close(resumed.ema.state_dict()[name], saved.ema.state_dict()[name])

    def test_a_checkpoint_of_another_architecture_is_rejected(self) -> None:
        _, path = self._saved_checkpoint()

        with self.assertRaisesRegex(ValueError, "unet"):
            self._setup_trainer(
                "flow",
                init_checkpoint=path,
                policy_params={"unet_dim": 16, "unet_dim_mults": (1, 2), "num_inference_steps": self.NUM_INFERENCE_STEPS},
            )

    def test_a_checkpoint_of_another_history_length_is_rejected(self) -> None:
        _, path = self._saved_checkpoint()

        with self.assertRaisesRegex(ValueError, "cond_dim|history_length"):
            self._setup_trainer("flow", init_checkpoint=path, history_length=self.HISTORY_LENGTH + 1)

    def test_a_checkpoint_of_another_execution_horizon_is_accepted(self) -> None:
        _, path = self._saved_checkpoint()

        resumed = self._setup_trainer("flow", init_checkpoint=path, execution_horizon=self.EXECUTION_HORIZON + 1)

        self.assertEqual(resumed.policy.execution_horizon, self.EXECUTION_HORIZON + 1)

    def test_a_checkpoint_with_non_finite_weights_is_rejected(self) -> None:
        _, path = self._saved_checkpoint()
        checkpoint = torch.load(path, weights_only=False)
        next(iter(checkpoint["model_state_dict"].values())).fill_(float("nan"))
        torch.save(checkpoint, path)

        with self.assertRaisesRegex(ValueError, "non-finite"):
            self._setup_trainer("flow", init_checkpoint=path)

    def test_a_missing_checkpoint_is_rejected_by_the_config(self) -> None:
        with self.assertRaises(FileNotFoundError):
            _minimal_dagger_config(init_checkpoint=Path("does_not_exist.pt"))

    def test_a_flow_trainer_evaluates_the_flow_policy_only(self) -> None:
        trainer = self._setup_trainer("flow", eval_episodes=2, eval_steps=2, num_workers=1)

        with mock.patch.object(trainer, "_build_policy", wraps=trainer._build_policy) as build, contextlib.redirect_stdout(io.StringIO()):
            metrics = trainer.evaluate_current_policy("flow evaluation")

        build.assert_not_called()
        self.assertEqual(metrics.num_episodes, 2)
        self.assertIsInstance(trainer.rollout_policy, FlowPolicy)
        self.assertNotIsInstance(trainer.rollout_policy, SafeFlowMPCPolicy)

    def test_an_evaluation_adds_its_wall_time_to_the_trained_policy_type(self) -> None:
        trainer = self._setup_trainer("flow", eval_episodes=2, eval_steps=2)

        with mock.patch("learning.dagger.dagger_trainer.evaluate_policy_rollouts", return_value=None), \
                mock.patch("learning.dagger.dagger_trainer.time.perf_counter", side_effect=[0.0, 2.0]):
            trainer.evaluate_current_policy("flow")

        self.assertEqual(trainer.timing.evaluation, {"flow": 2.0})

    def test_the_coverage_is_measured_on_the_evaluation_starts(self) -> None:
        trainer = self._setup_trainer("flow", eval_episodes=2, eval_steps=2)
        measured: list[np.ndarray] = []

        class FakeCoverage:
            def measure(self, queries: np.ndarray) -> str:
                measured.append(queries)
                return CoverageMetrics(1.0, 2.0, 0.5, len(queries))

        with mock.patch("learning.dagger.dagger_trainer.DatasetCoverage.from_dataset", return_value=FakeCoverage()), \
                contextlib.redirect_stdout(io.StringIO()):
            results = trainer.measure_coverage()

        self.assertEqual(results, CoverageMetrics(1.0, 2.0, 0.5, 2))
        self.assertEqual([queries.shape for queries in measured], [(2, self.COND_DIM)])
        self.assertGreaterEqual(trainer.timing.coverage, 0.0)

    def test_no_coverage_is_measured_without_an_evaluation(self) -> None:
        trainer = DaggerTrainer(_minimal_dagger_config(eval_episodes=0))
        self.assertIsNone(trainer.measure_coverage())

    def test_the_training_of_a_round_adds_its_wall_time(self) -> None:
        trainer = self._setup_trainer("flow")

        with mock.patch("learning.dagger.dataset_repository.LeRobotDataset", return_value=_IndexedDataset(2, self.PREDICTION_HORIZON)), \
                mock.patch("learning.dagger.dagger_trainer.resolve_round_steps", return_value=(1, 1.0)), \
                mock.patch.object(trainer, "train_policy_steps", return_value=0.5), \
                mock.patch("learning.dagger.dagger_trainer.time.perf_counter", side_effect=[3.0, 8.5]), \
                contextlib.redirect_stdout(io.StringIO()):
            trainer.train_on_aggregate("retrain", 1, 1.0)

        self.assertEqual(trainer.timing.training, 5.5)

    def _train_safeflow_round(self, trainer: DaggerTrainer, finite: list[bool]) -> tuple[list[int], mock.MagicMock]:
        """Train a round on a dataset whose frames have a path where ``finite``; the frame indices the batches hold, and the step resolver."""
        prepared = PreparedTrainingData(usable_mask=np.array(finite, dtype=bool))
        seen: list[int] = []

        def run_steps(loader: object, steps: int) -> float:
            del steps
            seen.extend(int(idx) for obs, _, _ in loader for idx in obs["observation.environment_state"][:, 0].tolist())
            return 0.5

        with mock.patch("learning.dagger.dataset_repository.LeRobotDataset", return_value=_IndexedDataset(len(finite), self.PREDICTION_HORIZON)), \
                mock.patch("learning.dagger.dagger_trainer.resolve_round_steps", return_value=(1, 1.0)) as resolve, \
                mock.patch.object(trainer.policy, "prepare_training_data", return_value=prepared), \
                mock.patch.object(trainer, "train_policy_steps", side_effect=run_steps), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            trainer.train_on_aggregate("retrain", 3, 1.0)
        self.output = output.getvalue()
        return seen, resolve

    def test_a_safeflow_round_trains_only_on_the_frames_with_a_path_and_resolves_its_steps_from_them(self) -> None:
        trainer = self._setup_trainer("surfacesafeflow")

        seen, resolve = self._train_safeflow_round(trainer, [True, False, True, True, False, True])

        self.assertEqual(sorted(seen), [0, 2, 3, 5])
        self.assertEqual(resolve.call_args.args[0], 4)
        self.assertIn("Training on 4 of 6 aggregated frames", self.output)

    def test_a_safeflow_round_collates_its_batches_with_the_safe_pairs(self) -> None:
        trainer = self._setup_trainer("surfacesafeflow")
        seen_indices: list[np.ndarray] = []

        def collate_extras(indices: np.ndarray) -> dict[str, torch.Tensor]:
            seen_indices.append(indices.copy())
            return {"paths": torch.zeros((len(indices), 1))}

        prepared = PreparedTrainingData(usable_mask=np.array([True, True]), collate_extras=collate_extras)

        with mock.patch("learning.dagger.dataset_repository.LeRobotDataset", return_value=_IndexedDataset(2, self.PREDICTION_HORIZON)), \
                mock.patch("learning.dagger.dagger_trainer.resolve_round_steps", return_value=(1, 1.0)), \
                mock.patch.object(trainer.policy, "prepare_training_data", return_value=prepared), \
                mock.patch.object(trainer, "train_policy_steps", side_effect=lambda loader, steps: float(next(iter(loader))[2]["paths"].sum())), \
                contextlib.redirect_stdout(io.StringIO()):
            trainer.train_on_aggregate("retrain", 3, 1.0)

        self.assertEqual(len(seen_indices), 1)
        self.assertEqual(sorted(seen_indices[0].tolist()), [0, 1])

    def test_a_safeflow_round_without_any_frame_with_a_path_is_rejected(self) -> None:
        trainer = self._setup_trainer("surfacesafeflow")

        with self.assertRaisesRegex(RuntimeError, "No valid frame of the dataset"):
            self._train_safeflow_round(trainer, [False, False])

    def test_dataset_repository_rejects_non_contiguous_index_column(self) -> None:
        dataset = _IndexedDataset(3, self.PREDICTION_HORIZON, indices=np.array([0, 2, 1], dtype=np.int64))
        repo = DatasetRepository("local/test", Path("unused"), self.PREDICTION_HORIZON, 7)

        with self.assertRaisesRegex(ValueError, "Dataset row positions"):
            repo.build_train_loader(dataset, batch_size=2, seed=0, policy_type="flow")

    def test_a_finished_round_reports_the_time_since_it_started(self) -> None:
        trainer = DaggerTrainer(_minimal_dagger_config())

        with mock.patch("learning.dagger.dagger_trainer.time.perf_counter", side_effect=[100.0, 160.0]):
            trainer._start_round()
            timing = trainer._finish_round()

        self.assertEqual(timing.total, 60.0)

    def test_an_evaluation_uses_the_explicit_states(self) -> None:
        trainer = self._setup_trainer("flow", eval_episodes=2, eval_steps=2, initial_states=[np.zeros(14)])

        with mock.patch("learning.dagger.dagger_trainer.evaluate_policy_rollouts", return_value=None) as evaluate:
            trainer.evaluate_current_policy("evaluation")

        self.assertIsNotNone(evaluate.call_args.kwargs["initial_states"])

    def test_the_evaluation_of_an_offline_start_is_one_labeled_evaluation_of_the_trained_policy(self) -> None:
        trainer = self._setup_trainer("flow", eval_episodes=1, dagger_iterations=0)
        object.__setattr__(trainer.cfg, "start_with_aggregation", False)  # the config would want an existing dataset
        labels: list[str] = []
        evaluation = DaggerEvalMetrics(success_rate=0.5, mean_steps=1.0, min_steps=1, max_steps=1, num_episodes=1)

        def record(label: str) -> DaggerEvalMetrics:
            labels.append(label)
            return evaluation

        with (
            mock.patch.object(trainer, "setup"),
            mock.patch.object(trainer, "train_on_aggregate"),
            mock.patch.object(trainer, "evaluate_current_policy", side_effect=record),
            mock.patch.object(trainer, "measure_coverage", return_value="coverage"),
            mock.patch.object(trainer, "save_checkpoints"),
            mock.patch.object(trainer, "save_round_summary") as save,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            trainer.run()

        self.assertEqual(labels, ["Round 0 flow evaluation"])
        self.assertEqual(save.call_args.kwargs["coverage"], "coverage")
        self.assertNotIn("safeflow_eval_metrics", save.call_args.kwargs)
        self.assertGreaterEqual(save.call_args.kwargs["timing"].total, 0.0)

    def test_setup_builds_the_safeflow_projector_on_the_trainers_simulator(self) -> None:
        trainer = self._setup_trainer("surfacesafeflow")

        self.assertIsInstance(trainer.policy, SafeFlowMPCPolicy)
        self.assertEqual(trainer.policy.projector.N, self.PREDICTION_HORIZON)
        self.assertIs(trainer.policy.projector.sim, trainer.simulator)

    def test_checkpoints_follow_the_documented_schema_and_rebuild_a_flow_policy(self) -> None:
        for policy_type in ("flow", "surfacesafeflow"):
            with self.subTest(policy_type=policy_type):
                trainer = self._setup_trainer(policy_type)
                checkpoint_dir = trainer.cfg.checkpoint_dir
                with contextlib.redirect_stdout(io.StringIO()):
                    trainer.save_checkpoints(training_round=2)

                # Both files evaluate_policy.py / resumption look for, always under the dagger prefix.
                self.assertTrue((checkpoint_dir / "dagger_iter_002.pt").exists())
                checkpoint = torch.load(checkpoint_dir / "dagger_checkpoint.pt", map_location="cpu", weights_only=True)
                self.assertEqual(
                    set(checkpoint),
                    {
                        "iteration", "model_state_dict", "ema_model_state_dict", "optimizer_state_dict",
                        "cond_dim", "action_dim", "prediction_horizon", "history_length", "execution_horizon", "unet",
                        "obs_feature_names", "policy_type", "flow_config",
                    },
                )
                self.assertEqual(checkpoint["iteration"], 2)
                self.assertEqual((checkpoint["cond_dim"], checkpoint["action_dim"]), (self.COND_DIM, 7))
                self.assertEqual(checkpoint["history_length"], self.HISTORY_LENGTH)
                self.assertEqual(checkpoint["execution_horizon"], self.EXECUTION_HORIZON)
                self.assertEqual(checkpoint["prediction_horizon"], self.PREDICTION_HORIZON)
                self.assertEqual(checkpoint["unet"], {"dim": self.UNET.dim, "dim_mults": list(self.UNET.dim_mults)})
                self.assertEqual(
                    checkpoint["obs_feature_names"],
                    ["observation.environment_state", "observation.state", "observation.history"],
                )
                self.assertEqual(checkpoint["policy_type"], policy_type)
                expected_flow_config = {
                    "num_inference_steps": self.NUM_INFERENCE_STEPS,
                    "position_scale": torch.as_tensor(trainer.simulator.position_scale, dtype=torch.float32).tolist(),
                    "trajectory_metric": FlowConfig().trajectory_metric,
                    "sobolev_alpha": FlowConfig().sobolev_alpha,
                }
                self.assertEqual(checkpoint["flow_config"], expected_flow_config)

                # 'flow' and 'surfacesafeflow' checkpoints are interchangeable: a bare FlowPolicy rebuilt
                # from the checkpoint's own metadata loads either one natively via policy.network.
                rebuilt = PolicyFactory.create(
                    PolicySpec(
                        policy_type="flow",
                        position_dim=checkpoint["action_dim"],
                        cond_dim=checkpoint["cond_dim"],
                        history_length=checkpoint["history_length"],
                        execution_horizon=checkpoint["execution_horizon"],
                        prediction_horizon=checkpoint["prediction_horizon"],
                        position_scale=tuple(checkpoint["flow_config"]["position_scale"]),
                        policy_params={
                            "unet_dim": checkpoint["unet"]["dim"],
                            "unet_dim_mults": tuple(checkpoint["unet"]["dim_mults"]),
                            "num_inference_steps": checkpoint["flow_config"]["num_inference_steps"],
                        },
                    ),
                    trainer.simulator,
                    trainer.seeded_config,
                )
                rebuilt.network.load_state_dict(checkpoint["ema_model_state_dict"])
                self.assertEqual(set(rebuilt.network.state_dict()), set(checkpoint["ema_model_state_dict"]))
                for name, value in rebuilt.network.state_dict().items():
                    torch.testing.assert_close(value, checkpoint["ema_model_state_dict"][name])


class _FakeRows:
    """The frames of a fake dataset as the trainer reads them: the states and the flattened labels of the rows."""

    def __init__(self, states: torch.Tensor, labels: torch.Tensor) -> None:
        self._columns = {"observation.state": list(states), "action": list(labels)}

    def select(self, indices: range) -> dict[str, list[torch.Tensor]]:
        return {name: column[indices.start : indices.stop] for name, column in self._columns.items()}


class _IndexedDataset:
    """Frames carrying their own index in ``observation.environment_state[:, 0]`` via ``hf_dataset``."""

    def __init__(
        self, frames: int, horizon: int = 16, action_dim: int = 7, *, indices: np.ndarray | None = None
    ) -> None:
        self._frames = frames
        self.hf_dataset = self
        self._table = {
            "observation.environment_state": np.arange(frames, dtype=np.float32)[:, None],
            "observation.state": np.zeros((frames, 1), dtype=np.float32),
            "observation.history": np.zeros((frames, 1), dtype=np.float32),
            "action": np.zeros((frames, horizon * action_dim), dtype=np.float32),
            "index": np.arange(frames, dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64),
        }

    def with_format(self, fmt: str) -> _IndexedDataset:
        del fmt
        return self

    def __getitem__(self, item: object) -> dict[str, np.ndarray]:
        return {key: val[item] for key, val in self._table.items()}

    def __len__(self) -> int:
        return self._frames


class _FramePaths:
    """The paths of the frames of a dataset, as ``SafePairs`` keeps them."""

    def __init__(self, paths: np.ndarray) -> None:
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)


class _FakeDataset:
    def __init__(self, frames: int, horizon: int, action_dim: int) -> None:
        self._frames = frames
        self.hf_dataset = _FakeRows(torch.zeros(frames, 4), torch.zeros(frames, horizon * action_dim))

    def __len__(self) -> int:
        return self._frames


class _FakeSafeSource:
    """Gives every frame a path from its index to its negative, and records its calls."""

    def __init__(self, horizon: int, position_dim: int) -> None:
        self._shape = (horizon, position_dim)
        self.calls: list[tuple[int, int]] = []  # (frames, index of the first)

    def build_safe_paths(self, states: np.ndarray, labels: np.ndarray, first_index: int) -> np.ndarray:
        self.calls.append((len(states), first_index))
        indices = (first_index + np.arange(len(states), dtype=np.float32)).reshape(-1, 1, 1, 1)
        along = np.linspace(0.0, 1.0, PATH_SEGMENTS + 1, dtype=np.float32).reshape(1, -1, 1, 1)
        return np.broadcast_to(indices * (1.0 - 2.0 * along), (len(states), PATH_SEGMENTS + 1, *self._shape)).copy()


class _FakePooledPairs(_FakeSafeSource):
    """Stands for ``PooledPairs``: entered as a context, called as the ``paths_of`` of ``SafePairs.update``."""

    CHUNK = PooledPairs.CHUNK
    instances: list[_FakePooledPairs] = []

    def __init__(
        self,
        config: object,
        horizon: int,
        seed: int,
        workers: int,
        *,
        reuse_safe_targets: bool = False,
        use_manifold: bool = False,
        trajectory_metric: str = "euclidean",
        sobolev_alpha: float = 1.0,
        use_surface_projector: bool = False,
        use_obstacle_manifold: bool = False,
        geodesic_interpolation: str = "pchip_cone",
    ) -> None:
        super().__init__(horizon, 2)
        self.workers = workers
        self.reuse_safe_targets = reuse_safe_targets
        self.use_manifold = use_manifold
        self.trajectory_metric = trajectory_metric
        self.sobolev_alpha = sobolev_alpha
        self.use_surface_projector = use_surface_projector
        self.use_obstacle_manifold = use_obstacle_manifold
        self.geodesic_interpolation = geodesic_interpolation
        _FakePooledPairs.instances.append(self)

    def __enter__(self) -> _FakePooledPairs:
        return self

    def __exit__(self, *exc_info: object) -> None:
        pass

    def __call__(self, states: np.ndarray, labels: np.ndarray, first_index: int) -> np.ndarray:
        return self.build_safe_paths(states, labels, first_index)


class FlowTrainingPreparerSafePairsTests(unittest.TestCase):
    """FlowTrainingPreparer gives every round the safe path of every frame of the dataset when enabled."""

    HORIZON = 3
    POSITION_DIM = 2

    def _preparer(
        self,
        *,
        use_safe_paths: bool = True,
        reuse_safe_targets: bool = False,
    ) -> tuple[FlowTrainingPreparer, Path, _FakeSafeSource]:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        sim = SimpleNamespace(surface=None)
        preparer = FlowTrainingPreparer(
            simulator=sim,  # type: ignore[arg-type]
            planner_config={"system": "fake"},
            prediction_horizon=self.HORIZON,
            position_scale=torch.ones(self.POSITION_DIM),
            use_safe_paths=use_safe_paths,
            reuse_safe_targets=reuse_safe_targets,
        )
        source = _FakeSafeSource(self.HORIZON, self.POSITION_DIM)
        preparer._safe_source = source
        return preparer, root, source

    def _prepare(
        self,
        preparer: FlowTrainingPreparer,
        root: Path,
        frames: int,
        *,
        num_workers: int = 1,
    ) -> tuple[PreparedTrainingData, str]:
        def load_slice(start: int) -> tuple[np.ndarray, np.ndarray]:
            count = frames - start
            return np.zeros((count, 4), dtype=float), np.zeros((count, self.HORIZON, self.POSITION_DIM), dtype=float)

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            prepared = preparer.prepare_training_data(
                frames, load_slice, root, self.POSITION_DIM, num_workers, seed=7
            )
        return prepared, output.getvalue()

    def test_the_first_round_of_a_run_gets_safe_paths_too(self) -> None:
        preparer, root, source = self._preparer()

        prepared, _ = self._prepare(preparer, root, 5)

        self.assertIsNotNone(prepared.collate_extras)
        self.assertEqual(len(prepared.usable_mask), 5)
        self.assertEqual(source.calls, [(5, 0)])

    def test_a_flow_policy_has_no_safe_paths(self) -> None:
        preparer, root, source = self._preparer(use_safe_paths=False)

        prepared, _ = self._prepare(preparer, root, 5)

        self.assertIsNone(prepared.usable_mask)
        self.assertIsNone(prepared.collate_extras)
        self.assertEqual(source.calls, [])

    def test_every_round_gets_the_paths_of_every_frame_kept_in_the_dataset_folder(self) -> None:
        preparer, root, source = self._preparer()

        prepared, output = self._prepare(preparer, root, 5)

        extras = prepared.collate_extras(np.arange(5))
        paths = extras["paths"].numpy()
        self.assertEqual(paths.shape, (5, PATH_SEGMENTS + 1, self.HORIZON, self.POSITION_DIM))
        np.testing.assert_array_equal(paths[:, 0, 0, 0], np.arange(5))
        np.testing.assert_array_equal(paths[:, -1, 0, 0], -np.arange(5))
        self.assertEqual(source.calls, [(5, 0)])
        self.assertTrue((root / "safe_pairs.npz").is_file())
        self.assertIn("Safe sources: 5 new frames, 5 in all (100% with a path)", output)

    def test_a_later_round_computes_only_the_paths_of_the_frames_added_since(self) -> None:
        preparer, root, source = self._preparer()
        self._prepare(preparer, root, 5)

        prepared, output = self._prepare(preparer, root, 8)

        self.assertEqual(source.calls, [(5, 0), (3, 5)])
        paths = prepared.collate_extras(np.arange(8))["paths"].numpy()
        np.testing.assert_array_equal(paths[:, 0, 0, 0], np.arange(8))
        self.assertIn("Safe sources: 3 new frames, 8 in all", output)

    def test_the_paths_kept_from_an_earlier_run_are_reused(self) -> None:
        preparer, root, _ = self._preparer()
        self._prepare(preparer, root, 5)
        resumed, _, source = self._preparer()

        prepared, _ = self._prepare(resumed, root, 5)

        self.assertEqual(len(prepared.usable_mask), 5)
        self.assertEqual(source.calls, [])

    def test_the_frames_without_a_path_are_reported(self) -> None:
        preparer, root, source = self._preparer()
        real_paths = source.build_safe_paths

        def half_without(states: np.ndarray, labels: np.ndarray, first_index: int) -> np.ndarray:
            paths = real_paths(states, labels, first_index)
            paths[::2] = np.nan
            return paths

        source.build_safe_paths = half_without

        _, output = self._prepare(preparer, root, 4)

        self.assertIn("(50% with a path)", output)

    def test_a_few_new_frames_are_computed_serially_whatever_the_workers(self) -> None:
        preparer, root, source = self._preparer()
        _FakePooledPairs.instances.clear()

        with mock.patch("learning.flow.flow_training_preparer.PooledPairs", _FakePooledPairs):
            self._prepare(preparer, root, _FakePooledPairs.CHUNK, num_workers=4)

        self.assertEqual(source.calls, [(_FakePooledPairs.CHUNK, 0)])
        self.assertEqual(_FakePooledPairs.instances, [])

    def test_many_new_frames_are_computed_by_the_pool_when_there_are_workers(self) -> None:
        preparer, root, source = self._preparer()
        _FakePooledPairs.instances.clear()
        frames = _FakePooledPairs.CHUNK + 1

        with mock.patch("learning.flow.flow_training_preparer.PooledPairs", _FakePooledPairs):
            prepared, _ = self._prepare(preparer, root, frames, num_workers=4)

        self.assertEqual(source.calls, [])
        (pool,) = _FakePooledPairs.instances
        self.assertEqual((pool.workers, pool.calls, len(prepared.usable_mask)), (4, [(frames, 0)], frames))

    def test_many_new_frames_are_computed_serially_with_a_single_worker(self) -> None:
        preparer, root, source = self._preparer()
        _FakePooledPairs.instances.clear()
        frames = _FakePooledPairs.CHUNK + 1

        with mock.patch("learning.flow.flow_training_preparer.PooledPairs", _FakePooledPairs):
            self._prepare(preparer, root, frames, num_workers=1)

        self.assertEqual(source.calls, [(frames, 0)])
        self.assertEqual(_FakePooledPairs.instances, [])

    def test_the_choice_of_the_pool_counts_the_new_frames_not_all_of_them(self) -> None:
        preparer, root, source = self._preparer()
        self._prepare(preparer, root, _FakePooledPairs.CHUNK + 1, num_workers=1)
        _FakePooledPairs.instances.clear()

        with mock.patch("learning.flow.flow_training_preparer.PooledPairs", _FakePooledPairs):
            self._prepare(preparer, root, _FakePooledPairs.CHUNK + 6, num_workers=4)

        self.assertEqual(source.calls[-1], (5, _FakePooledPairs.CHUNK + 1))
        self.assertEqual(_FakePooledPairs.instances, [])

    def test_reuse_safe_targets_forwards_flag_to_pool_and_serial_source(self) -> None:
        preparer_match, root_match, _ = self._preparer(reuse_safe_targets=True)
        _FakePooledPairs.instances.clear()
        with mock.patch("learning.flow.flow_training_preparer.PooledPairs", _FakePooledPairs):
            self._prepare(preparer_match, root_match, _FakePooledPairs.CHUNK + 1, num_workers=4)
        self.assertTrue(_FakePooledPairs.instances[0].reuse_safe_targets)

        preparer_mismatch, root_mismatch, _ = self._preparer(reuse_safe_targets=False)
        _FakePooledPairs.instances.clear()
        with mock.patch("learning.flow.flow_training_preparer.PooledPairs", _FakePooledPairs):
            self._prepare(preparer_mismatch, root_mismatch, _FakePooledPairs.CHUNK + 1, num_workers=4)
        self.assertFalse(_FakePooledPairs.instances[0].reuse_safe_targets)

        for expected in (True, False):
            preparer, root, _ = self._preparer(reuse_safe_targets=expected)
            preparer._safe_source = None
            with mock.patch("learning.flow.flow_training_preparer.select_projector_class"), \
                    mock.patch("learning.flow.flow_training_preparer.SafeSource") as safe_cls:
                safe_cls.return_value = _FakeSafeSource(self.HORIZON, self.POSITION_DIM)
                self._prepare(preparer, root, 2, num_workers=4)
            self.assertEqual(safe_cls.call_args.kwargs["reuse_safe_targets"], expected)

    def test_round_zero_offline_training_records_finite_train_loss(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        ckpt_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        trainer = DaggerTrainer(
            _minimal_dagger_config(
                start_with_aggregation=False,
                dagger_iterations=0,
                dataset_root=root,
                checkpoint_dir=ckpt_dir,
            )
        )
        trainer.simulator = object()
        trainer.policy = object()
        trainer.device = torch.device("cpu")
        trainer.seeded_config = {"system": "fake"}

        with (
            mock.patch.object(trainer, "setup"),
            mock.patch.object(trainer, "train_on_aggregate", return_value=0.1234),
            mock.patch.object(trainer, "evaluate_current_policy", return_value=None),
            mock.patch.object(trainer, "measure_coverage", return_value=None),
            mock.patch.object(trainer, "save_checkpoints"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            trainer.run()

        summary = yaml.safe_load((ckpt_dir / "training_summary.yaml").read_text())
        self.assertAlmostEqual(summary["rounds"][0]["train_loss"], 0.1234, places=6)

    def test_resolve_dataset_mode_skips_offline_pass_when_continuing_with_checkpoint(self) -> None:
        fresh_repo, fresh_root, fresh_start = resolve_dataset_mode(None, None, None, 123)
        self.assertTrue(fresh_start)
        self.assertEqual(fresh_repo, "local/franka_dagger_123")
        self.assertTrue(str(fresh_root).endswith("lerobot_dataset_franka_dagger_123"))

        existing = Path(self.enterContext(tempfile.TemporaryDirectory()))
        ckpt = existing / "dagger_checkpoint.pt"
        ckpt.write_bytes(b"ckpt")

        _, _, resume_only_start = resolve_dataset_mode("local/ds", existing, None, 123)
        self.assertFalse(resume_only_start)

        cont_repo, cont_root, cont_start = resolve_dataset_mode("local/ds", existing, ckpt, 123)
        self.assertEqual((cont_repo, cont_root, cont_start), ("local/ds", existing, True))

        with self.assertRaises(FileNotFoundError):
            resolve_dataset_mode("local/ds", existing / "missing_dataset", ckpt, 123)

    def test_preload_hf_tensors_slices_before_copy_to_writable_float32(self) -> None:
        obs_env = np.arange(12, dtype=np.float64).reshape(4, 3)
        obs_state = np.arange(8, dtype=np.float64).reshape(4, 2)
        obs_hist = np.arange(16, dtype=np.float64).reshape(4, 4)
        actions = np.arange(4 * 2 * 3, dtype=np.float64).reshape(4, 6)
        for arr in (obs_env, obs_state, obs_hist, actions):
            arr.setflags(write=False)

        class ReadOnlyDataset:
            def __init__(self) -> None:
                self.hf_dataset = self
                self._table = {
                    "observation.environment_state": obs_env,
                    "observation.state": obs_state,
                    "observation.history": obs_hist,
                    "action": actions,
                    "index": np.arange(4, dtype=np.int64),
                }

            def with_format(self, fmt: str) -> ReadOnlyDataset:
                del fmt
                return self

            def __getitem__(self, item: object) -> dict[str, np.ndarray]:
                return {key: val[item] for key, val in self._table.items()}

            def __len__(self) -> int:
                return 4

        repo = DatasetRepository("local/test", Path("unused"), prediction_horizon=2, position_dim=3)
        obs_tensors, action_tensors, usable = repo._preload_hf_tensors(ReadOnlyDataset(), np.array([1, 3], dtype=np.int64))
        self.assertEqual(usable.tolist(), [1, 3])
        self.assertEqual(obs_tensors["observation.environment_state"].dtype, torch.float32)
        self.assertTrue(obs_tensors["observation.environment_state"].is_contiguous())
        self.assertEqual(action_tensors.dtype, torch.float32)
        self.assertTrue(action_tensors.is_contiguous())
        self.assertEqual(tuple(action_tensors.shape), (2, 2, 3))
        np.testing.assert_allclose(obs_tensors["observation.environment_state"].numpy(), obs_env[[1, 3]].astype(np.float32))
        np.testing.assert_allclose(action_tensors.numpy(), actions[[1, 3]].reshape(2, 2, 3).astype(np.float32))
        obs_tensors["observation.environment_state"][0, 0] = -1.0
        action_tensors[0, 0, 0] = -2.0
        self.assertEqual(float(obs_env[1, 0]), 3.0)
        self.assertEqual(float(actions[1, 0]), 6.0)

    def test_open_writer_resumes_existing_dataset_even_when_start_with_aggregation_is_true(self) -> None:
        existing = Path(self.enterContext(tempfile.TemporaryDirectory()))
        features = {"observation.state": {"dtype": "float32", "shape": (14,), "names": None}}
        repo = DatasetRepository(repo_id="local/ds", root=existing, prediction_horizon=16, position_dim=7)
        resumed = object()

        with (
            mock.patch("learning.dagger.dataset_repository.LeRobotDatasetMetadata") as meta_cls,
            mock.patch("learning.dagger.dataset_repository.LeRobotDataset") as ds_cls,
        ):
            meta_cls.return_value = SimpleNamespace(features=features)
            ds_cls.resume.return_value = resumed
            writer = repo.open_writer(fps=10, features=features, start_with_aggregation=True)

        self.assertIs(writer, resumed)
        ds_cls.create.assert_not_called()
        ds_cls.resume.assert_called_once_with(repo_id="local/ds", root=existing)


if __name__ == "__main__":
    unittest.main()
