from __future__ import annotations

import copy
import gc
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
import torch
from tqdm.auto import tqdm

from learning.data_utils import build_dataset_features
from learning.models.action_policy import ActionPolicy
from learning.models.exponential_moving_average import ExponentialMovingAverage
from learning.models.policy_factory import PolicyFactory
from learning.models.policy_spec import PolicySpec
from learning.models.safe_source import SafeSource
from learning.models.surface_constraint_manifold import build_manifold_for_system
from planning.config import validate_system_config
from planning.planner_factory import PlannerFactory
from planning.projector.projection_config import ProjectionConfig
from systems.position_history import PositionHistory
from systems.seed_utils import default_action_noise_seed_for_config
from systems.system_factory import SystemFactory
from systems.system_simulator import SystemSimulator

if TYPE_CHECKING:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from torch.utils.data import DataLoader

from .checkpoint_store import CheckpointStore
from .collection import collect_dagger_rollouts
from .conditional_samples import ConditionalSamples, simulate_conditional_samples
from .dataset_coverage import CoverageMetrics, DatasetCoverage
from .dagger_config import DaggerConfig
from .dagger_eval_metrics import DaggerEvalMetrics
from .dataset_repository import DatasetRepository
from .episode_starts import EpisodeStarts
from .evaluation import evaluate_policy_rollouts
from .policy_action import build_policy_actions
from .pooled_conditional_samples import PooledConditionalSamples
from .pooled_pairs import PooledPairs
from .round_summary import RoundTiming, append_round_summary
from .rollout_pool import RolloutWorkerSpec
from .safe_pairs import SafePairs
from .utils import (
    apply_config_overrides,
    evaluation_seed_specs,
    print_rollout_metrics,
    resolve_initial_state_seed,
    resolve_round_steps,
    set_seed,
    with_seeded_initial_state_config,
)

WEIGHT_DECAY = 1e-7
MIN_LEARNING_RATE = 1e-7
ROLLOUT_DEVICE = torch.device("cpu")
COVERAGE_EPISODES = 50


class DaggerTrainer:
    """Orchestrates DAgger collection, safe-pair generation, policy optimization, evaluation, and checkpoints."""

    def __init__(self, cfg: DaggerConfig) -> None:
        self.cfg = cfg
        self.device: torch.device | None = None
        self.simulator: SystemSimulator | None = None
        self.seeded_config: Mapping[str, Any] | None = None
        self.policy: ActionPolicy | None = None
        self.rollout_policy: ActionPolicy | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.ema: ExponentialMovingAverage | None = None
        self.action_noise_seed = 0
        self.initial_state_seed = 0
        self.obs_feature_names: list[str] = []
        self.cond_dim = self.action_dim = self.prediction_horizon = 0
        self.timing = RoundTiming()
        self._round_started = time.perf_counter()
        self._safe_source: SafeSource | None = None
        self._checkpoints = CheckpointStore(cfg.checkpoint_dir)

    def _dataset_repo(self) -> DatasetRepository:
        return DatasetRepository(
            repo_id=self.cfg.repo_id,
            root=self.cfg.dataset_root,
            prediction_horizon=self.prediction_horizon,
            action_dim=self.action_dim,
        )

    def setup(self) -> None:
        set_seed(self.cfg.seed)
        self.seeded_config = with_seeded_initial_state_config(
            self.cfg.experiment_config,
            self.cfg.seed,
        )
        self.simulator = SystemFactory.create(self.seeded_config["system"], self.seeded_config)
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.action_noise_seed = default_action_noise_seed_for_config(self.seeded_config)
        self.initial_state_seed = resolve_initial_state_seed(self.seeded_config, self.cfg.seed)
        self.prediction_horizon = self.cfg.prediction_horizon
        expert_horizon = int(self.seeded_config["horizon"])
        if self.prediction_horizon > expert_horizon:
            raise ValueError(
                f"The policy's 'prediction_horizon' ({self.prediction_horizon}) must not exceed the expert's 'horizon' "
                f"({expert_horizon}): the expert's plan labels the policy's targets."
            )
        features = build_dataset_features(self.simulator, self.prediction_horizon, self.cfg.flow_config.history_length)
        self.obs_feature_names = [n for n in features if n.startswith("observation.")]
        environment_state_dim = int(features["observation.environment_state"]["shape"][0])
        history_dim = int(features["observation.history"]["shape"][0])
        self.action_dim = self.simulator.n
        self.cond_dim = environment_state_dim + history_dim

        self._dataset_repo().validate_if_exists(features)

        self.policy = self._build_policy(self.cfg.policy_type, self.device, self.simulator, self.seeded_config)
        self.rollout_policy = self._build_policy(self.cfg.policy_type, ROLLOUT_DEVICE, self.simulator, self.seeded_config)
        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(), lr=self.cfg.learning_rate, weight_decay=WEIGHT_DECAY
        )
        self.ema = ExponentialMovingAverage(self.policy)
        if self.cfg.init_checkpoint is not None:
            self._load_init_checkpoint(self.cfg.init_checkpoint)

        self.cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        print(f"Starting DAgger training for franka ({self.cfg.policy_type})")
        print(f"Device: {self.device} (rollouts on {ROLLOUT_DEVICE}); dataset_root={self.cfg.dataset_root}")
        print(
            "Schedule: "
            f"rounds={self.cfg.dagger_iterations}, "
            f"trajectories_per_round={self.cfg.trajectories_per_iteration}, "
            f"steps_per_trajectory={self.cfg.steps_per_trajectory}, "
            f"target_epochs={self.cfg.target_epochs_per_round}, "
            f"expert_beta={self.cfg.expert_beta_per_iteration}"
        )
        print(
            "Noise: "
            f"aggregation_std={self.cfg.action_noise_std:.6f}, "
            f"eval_std={self.cfg.eval_action_noise_std:.6f}, "
            f"seed={self.action_noise_seed}"
        )
        if self.cfg.start_with_aggregation:
            print("Mode: fresh DAgger collection before any offline pretraining")
        else:
            print("Mode: resume from existing expert dataset")

    def _load_init_checkpoint(self, path: Path) -> None:
        """Load weights, EMA, and optimizer state from ``path`` after validating architecture metadata."""
        assert self.policy is not None and self.optimizer is not None and self.device is not None
        expected = {
            "cond_dim": self.cond_dim,
            "action_dim": self.action_dim,
            "prediction_horizon": self.prediction_horizon,
            "history_length": self.cfg.flow_config.history_length,
            "unet": {"dim": self.cfg.unet.dim, "dim_mults": list(self.cfg.unet.dim_mults)},
        }
        self.ema, iteration = self._checkpoints.load_init(
            path,
            self.policy,
            self.optimizer,
            device=self.device,
            expected_metadata=expected,
        )
        print(f"Initialized from {path} (iteration {iteration})")

    def train_policy_steps(self, dataloader: DataLoader, num_steps: int) -> float:
        if self.policy is None or self.optimizer is None or self.device is None:
            raise RuntimeError("Trainer is not set up.")
        self.policy.train()
        for group in self.optimizer.param_groups:
            group["lr"] = self.cfg.learning_rate
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=2 * num_steps, eta_min=MIN_LEARNING_RATE
        )
        running_loss = 0.0
        iterator = iter(dataloader)
        with tqdm(range(1, num_steps + 1), desc="Train steps", leave=False, dynamic_ncols=True) as progress:
            for step in progress:
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(dataloader)
                    batch = next(iterator)
                observations, actions, paths, conditional_knots = batch
                observations = {key: value.to(self.device) for key, value in observations.items()}
                actions = actions.to(self.device)
                paths = paths.to(self.device) if paths is not None else None
                if conditional_knots is not None and self.device.type != "mps":
                    conditional_knots = conditional_knots.to(self.device)
                self.optimizer.zero_grad()
                loss = self.policy.compute_loss(observations, actions, paths, conditional_knots)
                loss.backward()
                self.optimizer.step()
                scheduler.step()
                assert self.ema is not None
                self.ema.update(self.policy)

                step_loss = float(loss.item())
                running_loss += step_loss
                progress.set_postfix(loss=f"{step_loss:.6f}", mean=f"{running_loss / float(step):.6f}")
        self.policy.eval()
        return running_loss / float(num_steps)

    def train_on_aggregate(self, label: str, training_round: int, target_epochs: float) -> float:
        assert self.simulator is not None and self.policy is not None
        assert self.optimizer is not None and self.device is not None
        print(f"\n=== {label} ===")
        started = time.perf_counter()
        repo = self._dataset_repo()
        dataset = repo.open_dataset()
        pairs = self._safe_pairs(dataset)
        samples = self._conditional_samples(dataset, pairs)
        loader, num_training_frames = repo.build_train_loader(
            dataset,
            batch_size=self.cfg.batch_size,
            seed=self.cfg.seed + training_round,
            policy_type=self.cfg.policy_type,
            pairs=pairs,
            samples=samples,
        )
        steps, approx = resolve_round_steps(
            num_training_frames,
            self.cfg.batch_size,
            target_epochs,
            self.cfg.max_train_steps,
        )
        print(f"Training on {num_training_frames} of {len(dataset)} aggregated frames")
        print(f"  optimizer_steps={steps} (~{approx:.2f} epochs at batch_size={self.cfg.batch_size})")
        mean_loss = self.train_policy_steps(loader, steps)
        print(f"  mean_step_loss={mean_loss:.6f}")
        self.timing.add_training(time.perf_counter() - started)
        return mean_loss

    def _safe_pairs(self, dataset: LeRobotDataset) -> SafePairs | None:
        """Compute or resume safe pairs for ``dataset`` when required by the policy."""
        assert self.policy is not None
        if not self.policy.requires_safe_paths:
            return None
        assert self.simulator is not None and self.seeded_config is not None
        pairs = SafePairs(
            self.cfg.dataset_root,
            self.prediction_horizon,
            self.action_dim,
            metadata={"seed": int(self.cfg.seed)},
        )
        repo = self._dataset_repo()
        load = lambda start: repo.load_state_action_slice(dataset, start)

        reuse_safe_targets = self.seeded_config.get("horizon") == self.prediction_horizon
        started, before = time.perf_counter(), len(pairs)
        if self.cfg.num_workers > 1 and len(dataset) - before > PooledPairs.CHUNK:
            with PooledPairs(
                self.seeded_config,
                self.prediction_horizon,
                self.cfg.seed,
                self.cfg.num_workers,
                reuse_safe_targets=reuse_safe_targets,
            ) as pairs_of:
                pairs.update(len(dataset), load, pairs_of)
        else:
            if self._safe_source is None:
                self._safe_source = SafeSource(
                    self.simulator,
                    ProjectionConfig.from_mapping(self.seeded_config),
                    self.prediction_horizon,
                    self.cfg.seed,
                    reuse_safe_targets=reuse_safe_targets,
                )
            pairs.update(len(dataset), load, self._safe_source.paths)
        usable = float(np.isfinite(pairs.paths).reshape(len(pairs), -1).all(axis=1).mean())
        print(
            f"Safe sources: {len(pairs) - before} new frames, {len(pairs)} in all ({100 * usable:.0f}% with a path), "
            f"{time.perf_counter() - started:.0f} s"
        )
        return pairs

    def _conditional_samples(self, dataset: LeRobotDataset, pairs: SafePairs | None) -> ConditionalSamples | None:
        """Simulate or resume the conditional samples of ``dataset`` when the policy's conditional paths are simulated."""
        assert self.policy is not None and self.simulator is not None and self.seeded_config is not None
        if not self.policy.requires_conditional_samples:
            return None

        samples = ConditionalSamples(
            self.cfg.dataset_root,
            self.prediction_horizon,
            self.action_dim,
            safe_paths=pairs is not None,
            metadata={"seed": int(self.cfg.seed)},
        )
        repo = self._dataset_repo()
        load = lambda start: repo.load_state_action_slice(dataset, start)
        started, before = time.perf_counter(), len(samples)
        paths_array = None if pairs is None else pairs.paths
        if self.cfg.num_workers > 1 and len(dataset) - before > PooledConditionalSamples.TASK_CHUNK:
            with PooledConditionalSamples(
                self.seeded_config,
                self.cfg.seed,
                self.cfg.num_workers,
                paths=paths_array,
            ) as samples_of:
                samples.update(len(dataset), load, samples_of)
        else:
            manifold = build_manifold_for_system(self.simulator)
            action_scale = torch.as_tensor(self.simulator.position_scale, dtype=torch.float32)

            def samples_of(states: np.ndarray, labels: np.ndarray, first_index: int) -> np.ndarray:
                chunk_paths = None if paths_array is None else paths_array[first_index : first_index + len(states)]
                return simulate_conditional_samples(
                    manifold, action_scale, states, labels, chunk_paths, first_index, self.cfg.seed
                )

            samples.update(len(dataset), load, samples_of)

        usable = float(np.isfinite(samples.knots).reshape(len(samples), -1).all(axis=1).mean())
        print(
            f"Conditional samples: {len(samples) - before} new frames, {len(samples)} in all ({100 * usable:.0f}% finite), "
            f"{time.perf_counter() - started:.0f} s"
        )
        return samples

    def _policy_spec(self, policy_type: str) -> PolicySpec:
        assert self.simulator is not None
        return PolicySpec(
            policy_type=policy_type,
            action_dim=self.action_dim,
            cond_dim=self.cond_dim,
            history_length=self.cfg.flow_config.history_length,
            execution_horizon=self.cfg.execution_horizon,
            prediction_horizon=self.prediction_horizon,
            unet_dim=self.cfg.unet.dim,
            unet_dim_mults=tuple(self.cfg.unet.dim_mults),
            num_inference_steps=self.cfg.flow_config.num_inference_steps,
            action_scale=tuple(self.simulator.position_scale.tolist()),
        )

    def _build_policy(
        self, policy_type: str, device: torch.device, simulator: SystemSimulator, planner_config: Mapping[str, Any]
    ) -> ActionPolicy:
        return PolicyFactory.create(self._policy_spec(policy_type), simulator, planner_config).to(device).eval()

    def _apply_runtime_config_overrides(
        self,
        config: dict[str, Any],
        *,
        tolerance_overrides: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        effective_tolerance_overrides = (
            tolerance_overrides if tolerance_overrides is not None else self.cfg.tolerance_overrides
        )
        return validate_system_config(apply_config_overrides(config, effective_tolerance_overrides or {}))

    def _sync_rollout_policy(self) -> None:
        assert self.rollout_policy is not None and self.ema is not None
        self.rollout_policy.load_state_dict({name: tensor.cpu() for name, tensor in self.ema.state_dict().items()})

    def _worker_spec(
        self, config: dict[str, Any], *, need_expert: bool, need_policy: bool
    ) -> RolloutWorkerSpec:
        assert self.simulator is not None and self.rollout_policy is not None
        policy_spec = None
        policy_state_dict = None
        if need_policy:
            policy_spec = self._policy_spec(self.cfg.policy_type)
            policy_state_dict = {
                name: tensor.detach().cpu().numpy() for name, tensor in self.rollout_policy.state_dict().items()
            }
        return RolloutWorkerSpec(
            config=dict(config),
            policy_spec=policy_spec,
            policy_state_dict=policy_state_dict,
            need_expert=need_expert,
        )

    def evaluate_current_policy(self, label: str) -> DaggerEvalMetrics | None:
        assert self.rollout_policy is not None and self.seeded_config is not None
        if self.cfg.eval_episodes == 0:
            return None
        started = time.perf_counter()
        eval_config = self._apply_runtime_config_overrides(
            copy.deepcopy(dict(self.seeded_config)),
            tolerance_overrides=self.cfg.eval_tolerance_overrides,
        )
        simulator = SystemFactory.create(eval_config["system"], eval_config)

        self._sync_rollout_policy()
        policy = self.rollout_policy

        def action_fn(obs: np.ndarray, history: np.ndarray) -> np.ndarray:
            return build_policy_actions(simulator, policy, obs, history, ROLLOUT_DEVICE)

        metrics = evaluate_policy_rollouts(
            simulator,
            self.cfg.eval_episodes,
            self.cfg.eval_steps or self.cfg.steps_per_trajectory,
            self.cfg.eval_seed_start,
            action_fn,
            self.cfg.flow_config.history_length,
            reset_fn=policy.reset,
            action_noise_std=self.cfg.eval_action_noise_std,
            action_noise_seed=self.action_noise_seed,
            initial_states=self.cfg.initial_states,
            goal_states=self.cfg.goal_states,
            num_workers=self.cfg.num_workers,
            worker_spec=self._worker_spec(eval_config, need_expert=False, need_policy=True),
        )
        if metrics is not None:
            print_rollout_metrics(label, "eval", metrics)
        self.timing.add_evaluation(self.cfg.policy_type, time.perf_counter() - started)
        return metrics

    def measure_coverage(self) -> CoverageMetrics | None:
        if self.cfg.eval_episodes == 0:
            return None
        assert self.seeded_config is not None
        started = time.perf_counter()
        coverage = DatasetCoverage.from_dataset(self.cfg.dataset_root)
        seeds = evaluation_seed_specs(min(self.cfg.eval_episodes, COVERAGE_EPISODES), self.cfg.eval_seed_start)
        config = self._apply_runtime_config_overrides(
            copy.deepcopy(dict(self.seeded_config)), tolerance_overrides=self.cfg.eval_tolerance_overrides
        )
        simulator = SystemFactory.create(config["system"], config)
        starts = EpisodeStarts.from_specs(simulator, self.cfg.initial_states, self.cfg.goal_states)
        queries = np.array(
            [self._start_features(simulator, starts.begin(simulator, index, seed)) for index, seed in enumerate(seeds)]
        )
        result = coverage.measure(queries)
        print(
            f"Coverage of the evaluation starts: median distance {result.median:.2f}, "
            f"{100 * result.far_fraction:.0f}% farther than the dataset's own episodes (p90)"
        )
        self.timing.coverage = time.perf_counter() - started
        return result

    def _start_features(self, simulator: SystemSimulator, initial_state: np.ndarray) -> np.ndarray:
        history = PositionHistory(simulator.n, self.cfg.flow_config.history_length)
        history.reset(initial_state)
        observed = simulator.policy_observation(simulator.observe(initial_state), history.flat)
        return np.concatenate([observed["observation.environment_state"], observed["observation.history"]])

    def save_round_summary(
        self,
        round_index: int,
        train_loss: float | None,
        eval_metrics: DaggerEvalMetrics | None,
        aggregation_metrics: DaggerEvalMetrics | None = None,
        latest_checkpoint: str | None = None,
        iteration_checkpoint: str | None = None,
        timing: RoundTiming | None = None,
        coverage: CoverageMetrics | None = None,
    ) -> None:
        append_round_summary(
            self.cfg.checkpoint_dir / "training_summary.yaml",
            round_index,
            train_loss,
            eval_metrics,
            aggregation_metrics,
            latest_checkpoint,
            iteration_checkpoint,
            timing,
            coverage,
        )

    def _start_round(self) -> None:
        self.timing = RoundTiming()
        self._round_started = time.perf_counter()

    def _finish_round(self) -> RoundTiming:
        self.timing.total = time.perf_counter() - self._round_started
        return self.timing

    def save_checkpoints(self, training_round: int) -> None:
        assert self.policy is not None and self.optimizer is not None and self.ema is not None and self.simulator is not None
        data: dict[str, Any] = {
            "iteration": training_round,
            "model_state_dict": self.policy.state_dict(),
            "ema_model_state_dict": self.ema.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "cond_dim": self.cond_dim,
            "action_dim": self.action_dim,
            "prediction_horizon": self.prediction_horizon,
            "history_length": self.cfg.flow_config.history_length,
            "execution_horizon": self.cfg.execution_horizon,
            "unet": {"dim": self.cfg.unet.dim, "dim_mults": list(self.cfg.unet.dim_mults)},
            "obs_feature_names": self.obs_feature_names,
            "policy_type": self.cfg.policy_type,
            "flow_config": {
                "num_inference_steps": self.cfg.flow_config.num_inference_steps,
                "action_scale": self.simulator.position_scale.tolist(),
            },
        }
        latest_checkpoint, iteration_checkpoint = self._checkpoints.save(training_round, data)
        print(f"Saved checkpoints: {latest_checkpoint} and {iteration_checkpoint}")

    def run(self) -> None:
        self.setup()
        assert self.simulator is not None and self.policy is not None
        assert self.device is not None and self.seeded_config is not None

        if not self.cfg.start_with_aggregation:
            self._start_round()
            initial_loss = self.train_on_aggregate(
                "Initial offline training pass",
                0,
                self.cfg.target_epochs_per_round[0],
            )
            initial = self.evaluate_current_policy(f"Round 0 {self.cfg.policy_type} evaluation")
            initial_coverage = self.measure_coverage()

            self.save_checkpoints(0)
            self.save_round_summary(
                round_index=0,
                train_loss=initial_loss,
                eval_metrics=initial,
                latest_checkpoint=str(self._checkpoints.latest_path()),
                iteration_checkpoint=str(self._checkpoints.iteration_path(0)),
                timing=self._finish_round(),
                coverage=initial_coverage,
            )
            if self.cfg.dagger_iterations == 0:
                print("No DAgger refinements requested (--dagger-iterations 0).")
                return
            rounds = range(1, self.cfg.dagger_iterations + 1)
        else:
            if self.cfg.dagger_iterations == 0:
                raise ValueError(
                    "Fresh DAgger mode requires at least one aggregation round; "
                    "set --dagger-iterations to a positive value."
                )
            rounds = range(self.cfg.dagger_iterations)

        for index in rounds:
            self._start_round()
            if self.cfg.start_with_aggregation:
                schedule = index
                display = index + 1
                print(f"\n=== DAgger round {display}/{self.cfg.dagger_iterations}: aggregate ===")
            else:
                schedule = index - 1
                display = index
                print(f"\n=== DAgger refinement {display}/{self.cfg.dagger_iterations}: aggregate ===")

            mode = (
                self.cfg.training_curriculum[schedule]
                if self.cfg.training_curriculum is not None
                else ("config" if self.cfg.initial_states or self.cfg.goal_states else "random")
            )
            round_initial_states = self.cfg.initial_states if mode == "config" else None
            round_goal_states = self.cfg.goal_states if mode == "config" else None
            round_initial_state_seed = (
                self.cfg.round_seeds[schedule]
                if self.cfg.round_seeds is not None
                else self.initial_state_seed
            )
            collection_config = apply_config_overrides(
                self._apply_runtime_config_overrides(copy.deepcopy(dict(self.seeded_config))), {"randomize_goal": True}
            )
            print(f"Aggregation goal source: {mode}")

            collection_started = time.perf_counter()
            simulator = SystemFactory.create(collection_config["system"], collection_config)
            planner = PlannerFactory.create(collection_config["expert"], simulator, collection_config)

            round_beta = self.cfg.expert_beta_per_iteration[schedule]
            print(f"Aggregation execution policy: expert_beta={round_beta:.3f}")

            features = build_dataset_features(simulator, self.prediction_horizon, self.cfg.flow_config.history_length)
            writer = self._dataset_repo().open_writer(
                fps=int(1 / simulator.dt),
                features=features,
                start_with_aggregation=self.cfg.start_with_aggregation,
            )

            try:
                assert self.rollout_policy is not None

                def action_fn(obs: np.ndarray, history: np.ndarray) -> np.ndarray:
                    return build_policy_actions(simulator, self.rollout_policy, obs, history, ROLLOUT_DEVICE)

                self._sync_rollout_policy()
                metrics = collect_dagger_rollouts(
                    simulator=simulator,
                    expert_planner=planner,
                    dataset_writer=writer,
                    trajectories_per_iteration=self.cfg.trajectories_per_iteration[schedule],
                    steps_per_trajectory=self.cfg.steps_per_trajectory,
                    action_noise_std=self.cfg.action_noise_std,
                    action_noise_seed=self.action_noise_seed,
                    initial_state_seed=round_initial_state_seed,
                    initial_states=round_initial_states,
                    goal_states=round_goal_states,
                    expert_mixing_beta=round_beta,
                    prediction_horizon=self.prediction_horizon,
                    history_length=self.cfg.flow_config.history_length,
                    execution_horizon=self.cfg.execution_horizon,
                    round_index=schedule,
                    restart_initial_state_round=self.cfg.restart_round_seed,
                    policy_action_fn=action_fn,
                    policy_reset_fn=self.rollout_policy.reset,
                    policy_external_step_fn=self.rollout_policy.notify_external_step,
                    num_workers=self.cfg.num_workers,
                    worker_spec=self._worker_spec(
                        collection_config,
                        need_expert=True,
                        need_policy=round_beta < 1.0,
                    ),
                )
                if metrics.num_episodes == 0:
                    raise RuntimeError("DAgger aggregation produced no valid episodes; skipping retraining.")
            finally:
                writer.finalize()
                del writer
                gc.collect()
            self.timing.collection = time.perf_counter() - collection_started

            print_rollout_metrics(
                label=f"Round {display} aggregation"
                if self.cfg.start_with_aggregation
                else f"Refinement {display} aggregation",
                prefix="aggregation",
                metrics=metrics,
            )
            print(f"aggregation_goal_source: {mode}")

            train_loss = self.train_on_aggregate(
                f"DAgger round {display}/{self.cfg.dagger_iterations}: retrain"
                if self.cfg.start_with_aggregation
                else f"DAgger refinement {display}/{self.cfg.dagger_iterations}: retrain",
                training_round=index,
                target_epochs=self.cfg.target_epochs_per_round[schedule],
            )
            stage = "Round" if self.cfg.start_with_aggregation else "Refinement"
            eval_metrics = self.evaluate_current_policy(f"{stage} {display} {self.cfg.policy_type} evaluation")
            coverage = self.measure_coverage()

            self.save_checkpoints(training_round=index)
            self.save_round_summary(
                round_index=index,
                train_loss=train_loss,
                eval_metrics=eval_metrics,
                aggregation_metrics=metrics,
                latest_checkpoint=str(self._checkpoints.latest_path()),
                iteration_checkpoint=str(self._checkpoints.iteration_path(index)),
                timing=self._finish_round(),
                coverage=coverage,
            )


__all__ = [
    "COVERAGE_EPISODES",
    "DaggerTrainer",
    "MIN_LEARNING_RATE",
    "ROLLOUT_DEVICE",
    "WEIGHT_DECAY",
]
