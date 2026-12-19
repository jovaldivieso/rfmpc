from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from systems.system_simulator import SystemSimulator


def build_policy_action_chunk(
    simulator: SystemSimulator,
    policy,
    observation: np.ndarray,
    history: np.ndarray,
    device: torch.device,
    *,
    planner_state: np.ndarray | None = None,
) -> np.ndarray:
    """Query the policy once and return its full action chunk ``(horizon, nu)``.

    ``history`` is the history of positions of the rollout (``PositionHistory.flat``). When ``planner_state`` is
    given (SafeFlowMPC Eq. 10 & Eq. 12), it replaces ``observation.state`` for the safety filter while keeping
    ``observation.environment_state`` and ``observation.history`` from the measured plant state.
    """
    policy_observation = simulator.policy_observation(observation, history)
    if planner_state is not None:
        policy_observation["observation.state"] = np.asarray(planner_state, dtype=np.float32)
    policy_input = {
        name: torch.as_tensor(
            np.expand_dims(policy_observation[name], axis=0),
            dtype=torch.float32,
        ).to(device)
        for name in policy_observation
    }

    with torch.inference_mode():
        chunk = policy.select_action(policy_input)

    if chunk.ndim != 3 or chunk.shape[1] < policy.execution_horizon:
        raise ValueError("Policy must return an action chunk shaped (batch, horizon >= execution_horizon, nu).")
    return chunk[0].detach().cpu().numpy().astype(float)


def apply_execution_noise(
    action: np.ndarray,
    action_noise_std: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    if action_noise_std <= 0.0:
        return action
    if rng is None:
        rng = np.random.default_rng()
    noise = rng.normal(0.0, action_noise_std, size=action.shape).astype(action.dtype, copy=False)
    return action + noise


def make_policy_action_chunk_fn(
    simulator: SystemSimulator,
    policy,
    *,
    planner_state_fn: Callable[[], np.ndarray | None] | None = None,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Bind ``build_policy_action_chunk`` on CPU for a worker simulator and policy."""
    return lambda observation, history: build_policy_action_chunk(
        simulator,
        policy,
        observation,
        history,
        torch.device("cpu"),
        planner_state=None if planner_state_fn is None else planner_state_fn(),
    )
