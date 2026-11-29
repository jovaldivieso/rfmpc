from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple, Protocol

import numpy as np
import torch

from learning.policy_factory import PolicyFactory
from learning.policy_spec import PolicySpec
from planning.planner import Planner
from planning.planner_factory import PlannerFactory
from planning.planners.ompl_path_generator import initialize_ompl
from systems.system_factory import SystemFactory
from systems.system_simulator import SystemSimulator


_worker: RolloutWorker | None = None  # the one of this process of a pool


class RolloutWorkerSpec(NamedTuple):
    """Picklable specification for constructing a rollout worker's simulator, expert planner, and CPU policy."""

    config: dict[str, Any]
    policy_spec: PolicySpec | None = None
    policy_state_dict: dict[str, torch.Tensor | np.ndarray] | None = None
    need_expert: bool = True


class RunnerSettings(Protocol):
    """The settings of a pool of workers: they build the runner of one worker, a callable that runs one task."""

    def build_runner(
        self, simulator: SystemSimulator, expert_planner: Planner | None, policy
    ) -> Callable[[Any], Any]: ...


class RolloutWorker:
    """The state of one process of a rollout pool: the simulator, the expert planner and the CPU policy built from the
    spec, and the runner its settings build (a ``RolloutCollector`` or a ``RolloutEvaluator``).

    Called with a task: an attempt index when collecting, an ``(episode index, seed spec)`` pair when evaluating.
    """

    def __init__(self, spec: RolloutWorkerSpec, settings: RunnerSettings) -> None:
        torch.set_num_threads(1)
        initialize_ompl(spec.config["ompl_seed"])  # a spawned process has its own OMPL globals
        self.simulator = SystemFactory.create(spec.config["system"], spec.config)
        planner = PlannerFactory.create(spec.config["expert"], self.simulator, spec.config) if spec.need_expert else None
        self.policy = self._build_policy(spec)
        self._runner = settings.build_runner(self.simulator, planner, self.policy)

    def _build_policy(self, spec: RolloutWorkerSpec):
        if spec.policy_spec is None:
            return None
        policy = PolicyFactory.create(spec.policy_spec, self.simulator, spec.config)
        policy.network.to(torch.device("cpu")).eval()
        if spec.policy_state_dict is not None:
            policy.network.load_state_dict({k: torch.as_tensor(v) for k, v in spec.policy_state_dict.items()})
        return policy

    def __call__(self, task: int | tuple[int, int]) -> Any:
        return self._runner(task)


def _init_rollout_worker(spec: RolloutWorkerSpec, settings: RunnerSettings) -> None:
    global _worker
    _worker = RolloutWorker(spec, settings)


def _run_worker_task(task: int | tuple[int, int]) -> Any:
    assert _worker is not None
    return _worker(task)


class RolloutPool:
    """Context-managed ``spawn`` worker pool shared by parallel collection and evaluation rollouts."""

    def __init__(self, spec: RolloutWorkerSpec, settings: RunnerSettings, num_workers: int, max_tasks: int) -> None:
        self._spec = spec
        self._settings = settings
        self._pool_size = max(1, min(int(num_workers), int(max_tasks)))
        self._pool: multiprocessing.pool.Pool | None = None

    def __enter__(self) -> RolloutPool:
        self._pool = multiprocessing.get_context("spawn").Pool(
            self._pool_size,
            initializer=_init_rollout_worker,
            initargs=(self._spec, self._settings),
        )
        self._pool.__enter__()
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._pool is not None:
            self._pool.__exit__(*exc_info)
            self._pool = None

    def map(self, tasks: Sequence[int | tuple[int, int]]) -> list[Any]:
        if self._pool is None:
            raise RuntimeError("RolloutPool must be entered as a context manager before calling map().")
        return self._pool.map(_run_worker_task, list(tasks))
