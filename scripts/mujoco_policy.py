"""Roll a trained policy or configured expert planner out in the 1 kHz torque-controlled MuJoCo physics backend.

Example:
    venv/bin/python -m scripts.mujoco_policy \
        --model-dir outputs/train_dagger/franka_obstaclemaniflow_sink_wipe_v1/dagger_checkpoint.pt \
        --expert-config scripts/config/franka_sink_wipe_config.yaml \
        --policy-config outputs/train_dagger/franka_obstaclemaniflow_sink_wipe_v1/policy_config.yaml \
        --seeds "[0, 2]" --num-steps 100 --interpolator zoh_jerk \
        --tolerance-overrides "{'pos_tol': 0.05, 'rot_tol': 0.50, 'vel_tol': 0.03}"

    mjpython -m scripts.mujoco_policy \
        --expert \
        --expert-config scripts/config/franka_upright_transport_config.yaml \
        --interpolator cubic_spline \
        --seeds "[0, 1, 2, 3, 4]" --num-steps 150 --viewer
"""

from __future__ import annotations

import argparse
import ast
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import mujoco
import mujoco.viewer
import numpy as np
import torch

from learning.action_policy import ActionPolicy
from learning.dagger.episode_surface_stats import EpisodeSurfaceStats, compute_trajectory_surface_stats
from learning.dagger.evaluation_plant import MujocoEvaluationPlant
from learning.dagger.utils import sample_initial_state
from learning.policy_factory import PolicyFactory
from planning.config import load_and_validate_system_config, validate_system_config
from planning.planner import Planner
from planning.planner_factory import PlannerFactory
from planning.planner_solve_error import PlannerSolveError
from planning.planners.ompl_path_generator import initialize_ompl
from systems.franka.franka_system import FrankaSystem
from systems.mujoco.mujoco_pd_simulator import (
    MujocoPdSimulator,
    PdControllerConfig,
    PhysicsRolloutMetrics,
    PhysicsStepTelemetry,
    aggregate_rollout_metrics,
)
from systems.mujoco.reference_interpolator import create_interpolator
from systems.rollout.position_history import PositionHistory
from systems.rollout.rollout_termination_tracker import RolloutTerminationTracker
from systems.rollout.seed_utils import default_action_noise_seed_for_config, torch_inference_seed_for_rollout
from systems.system_factory import SystemFactory

from learning.checkpoint_loader import checkpoint_policy_type, load_policy

PLAYBACK_SUBSTEP_STRIDE = 10  # 1 kHz / 10 = 100 Hz smooth MuJoCo viewer playback frames
EPISODE_PAUSE_SECONDS = 0.8


@dataclass(frozen=True)
class MujocoRolloutResult:
    """Outcome, recorded playback trajectory, and closed-loop physics metrics of one MuJoCo rollout."""

    seed: int
    outcome: str
    detail: str
    steps: int
    pos_error_m: float
    rot_error_rad: float
    max_speed_rad_s: float
    surface: EpisodeSurfaceStats | None
    physics: PhysicsRolloutMetrics
    goal: np.ndarray
    playback_qpos: np.ndarray
    frame_dt: float
    kin_collision_steps: int = 0
    first_kin_collision: str = ""


class RolloutController(Protocol):
    """Unified interface for running policies and expert planners in ``run_mujoco_rollout``."""

    execution_horizon: int
    history_length: int
    uses_planned_state: bool

    def reset(self) -> None:
        ...

    def select_action_chunk(
        self,
        dyn: FrankaSystem,
        observation: np.ndarray,
        history_flat: np.ndarray,
        planned_state: np.ndarray | None,
        device: torch.device,
    ) -> np.ndarray:
        ...


class PlannerRolloutAdapter:
    """Adapts a ``Planner`` to ``RolloutController`` for closed-loop MuJoCo evaluation."""

    execution_horizon = 1
    history_length = 1
    uses_planned_state = False

    def __init__(self, planner: Planner) -> None:
        self._planner = planner

    def reset(self) -> None:
        self._planner.reset()

    def select_action_chunk(
        self,
        dyn: FrankaSystem,
        observation: np.ndarray,
        history_flat: np.ndarray,
        planned_state: np.ndarray | None,
        device: torch.device,
    ) -> np.ndarray:
        del dyn, history_flat, planned_state, device
        return np.asarray(self._planner.plan(observation).actions, dtype=float)


class PolicyRolloutAdapter:
    """Adapts an ``ActionPolicy`` to ``RolloutController`` for closed-loop MuJoCo evaluation."""

    uses_planned_state = True

    def __init__(self, policy: ActionPolicy) -> None:
        self._policy = policy
        self.execution_horizon = int(policy.execution_horizon)
        self.history_length = int(policy.history_length)

    def reset(self) -> None:
        self._policy.reset()

    def select_action_chunk(
        self,
        dyn: FrankaSystem,
        observation: np.ndarray,
        history_flat: np.ndarray,
        planned_state: np.ndarray | None,
        device: torch.device,
    ) -> np.ndarray:
        policy_obs = dyn.policy_observation(observation, history_flat)
        if planned_state is not None:
            policy_obs["observation.state"] = planned_state.astype(np.float32)
        policy_input = {name: torch.as_tensor(value)[None].to(device) for name, value in policy_obs.items()}
        with torch.inference_mode():
            return self._policy.select_action(policy_input)[0].detach().cpu().numpy().astype(float)


def run_mujoco_rollout(
    dyn: FrankaSystem,
    mj_sim: MujocoPdSimulator,
    controller: RolloutController,
    initial_state: np.ndarray,
    seed: int,
    num_steps: int,
    device: torch.device,
    *,
    action_noise_seed: int,
    kinematic_replay: bool = False,
    continue_on_collision: bool = False,
) -> MujocoRolloutResult:
    """Execute one closed-loop rollout in MuJoCo (1 kHz PD tracking or kinematic replay)."""
    plant = (
        MujocoEvaluationPlant(dyn, physics_sim=mj_sim)
        if (not kinematic_replay and controller.uses_planned_state)
        else None
    )
    if plant is not None:
        state = plant.reset(initial_state)
    else:
        state = dyn.reset(initial_state)
        state = mj_sim.reset(state, goal=dyn.goal) if not kinematic_replay else state
        if kinematic_replay:
            mj_sim.set_kinematic_state(state)
    exec_horizon = controller.execution_horizon
    hist_len = controller.history_length

    torch.manual_seed(torch_inference_seed_for_rollout(action_noise_seed, seed_spec=seed))
    termination = RolloutTerminationTracker(dyn)
    controller.reset()
    history = PositionHistory(dyn.n, hist_len)
    history.reset(state)

    visited_q = [np.asarray(state[: dyn.n], dtype=float).copy()]
    playback_frames = [
        np.asarray(state[: dyn.n], dtype=float).copy()
        if kinematic_replay
        else mj_sim.data.qpos.copy()
    ]
    substep_counter = [0]

    def record_substep() -> None:
        substep_counter[0] += 1
        if substep_counter[0] % PLAYBACK_SUBSTEP_STRIDE == 0:
            playback_frames.append(mj_sim.data.qpos.copy())

    telemetry_log: list[PhysicsStepTelemetry] = []
    outcome, detail = "timeout", ""
    kin_collision_steps = 0
    first_kin_collision = ""
    step = 0
    if termination.update(state):
        outcome = "reached"

    block_chunk: np.ndarray | None = None
    block_step = 0
    while outcome != "reached" and step < num_steps:
        observation = dyn.observe(state)
        if block_step == 0:
            try:
                planned_state = None if plant is None else plant.current_planner_state()
                block_chunk = controller.select_action_chunk(
                    dyn, observation, history.flat, planned_state, device
                )
            except PlannerSolveError as error:
                outcome, detail = "solve_failure", str(error)[:80]
                break

        assert block_chunk is not None
        step += 1
        if kinematic_replay:
            state = dyn.step(state, block_chunk[block_step])
            playback_frames.append(np.asarray(state[: dyn.n], dtype=float).copy())
        elif plant is not None:
            state, telemetry = plant.step_with_telemetry(state, block_chunk[block_step:], on_substep=record_substep)
            telemetry_log.append(telemetry)
        else:
            state, telemetry = mj_sim.step_control_period(block_chunk[block_step:], on_substep=record_substep)
            telemetry_log.append(telemetry)

        block_step = (block_step + 1) % exec_horizon
        visited_q.append(np.asarray(state[: dyn.n], dtype=float).copy())
        history.push(state)

        if dyn.collides(state):
            link, obs_idx = dyn.last_collision_contact()
            hit_tag = f"{link}:{obs_idx}"
            kin_collision_steps += 1
            if not first_kin_collision:
                first_kin_collision = hit_tag
            if not continue_on_collision:
                outcome, detail = "collision", hit_tag
                break
        if termination.update(state):
            outcome = "reached"
            break

    pos_err, rot_err = dyn.compute_goal_errors(state)
    max_speed = float(np.abs(state[dyn.n : 2 * dyn.n]).max())
    surface_stats = compute_trajectory_surface_stats(dyn, np.asarray(visited_q, dtype=float)) if dyn.surface else None
    physics_metrics = aggregate_rollout_metrics(telemetry_log)
    frame_dt = dyn.dt if kinematic_replay else PLAYBACK_SUBSTEP_STRIDE * float(mj_sim.model.opt.timestep)
    return MujocoRolloutResult(
        seed=seed,
        outcome=outcome,
        detail=detail,
        steps=step,
        pos_error_m=pos_err,
        rot_error_rad=rot_err,
        max_speed_rad_s=max_speed,
        surface=surface_stats,
        physics=physics_metrics,
        goal=dyn.goal.copy(),
        playback_qpos=np.asarray(playback_frames, dtype=float),
        frame_dt=float(frame_dt),
        kin_collision_steps=kin_collision_steps,
        first_kin_collision=first_kin_collision,
    )


def _play_rollouts_in_viewer(dyn: FrankaSystem, mj_sim: MujocoPdSimulator, results: list[MujocoRolloutResult], speed: float) -> None:
    print("Playing recorded rollouts smoothly in MuJoCo viewer (close window or Ctrl+C to stop)...", flush=True)
    zero_tail = np.zeros(2 * dyn.n, dtype=float)
    rate = max(float(speed), 1e-3)
    with mujoco.viewer.launch_passive(mj_sim.model, mj_sim.data) as viewer:
        try:
            while viewer.is_running():
                for res in results:
                    if not viewer.is_running():
                        break
                    if mj_sim.goal_site_id >= 0:
                        mj_sim.model.site_pos[mj_sim.goal_site_id] = res.goal[:3]
                    step_dt = res.frame_dt / rate
                    next_t = time.perf_counter()
                    for qpos in res.playback_qpos:
                        if not viewer.is_running():
                            break
                        if len(qpos) == mj_sim.model.nq:
                            mj_sim.set_full_qpos(qpos)
                        else:
                            mj_sim.set_kinematic_state(np.concatenate([qpos, zero_tail]))
                        viewer.sync()
                        next_t += step_dt
                        sleep_s = next_t - time.perf_counter()
                        if sleep_s > 0.0:
                            time.sleep(sleep_s)
                    pause_end = time.perf_counter() + EPISODE_PAUSE_SECONDS
                    while viewer.is_running() and time.perf_counter() < pause_end:
                        time.sleep(0.05)
        except KeyboardInterrupt:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default=None, help="DAgger checkpoint (.pt)")
    parser.add_argument("--expert", action="store_true", help="roll out the configured expert planner instead of a checkpoint")
    parser.add_argument("--policy-type", choices=list(PolicyFactory.names()), default=None)
    parser.add_argument("--expert-config", type=Path, default=Path("scripts/config/franka_sink_wipe_config.yaml"))
    parser.add_argument("--policy-config", type=Path, default=None)
    parser.add_argument("--seeds", type=str, default="[0]")
    parser.add_argument("--num-steps", type=int, default=150)
    parser.add_argument("--tolerance-overrides", type=str, default=None)
    parser.add_argument("--interpolator", choices=["zoh_jerk", "cubic_spline"], default="zoh_jerk")
    parser.add_argument("--no-feedforward", action="store_true", help="disable M(q) qdd_ref inverse-dynamics FF")
    parser.add_argument("--kinematic-replay", action="store_true", help="replay kinematic integrator states via mj_forward")
    parser.add_argument(
        "--continue-on-collision",
        action="store_true",
        help="do not abort on dyn.collides(); keep stepping through physical MuJoCo contacts to goal/timeout",
    )
    parser.add_argument("--viewer", action="store_true", help="open interactive MuJoCo passive viewer")
    parser.add_argument("--no-viewer", action="store_true", help="run headless evaluation (default unless --viewer)")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed when --viewer is active")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    args = parser.parse_args()

    if args.expert and args.model_dir is not None:
        parser.error("Pass either --expert or --model-dir, not both.")
    if not args.expert and args.model_dir is None:
        parser.error("Either --model-dir or --expert is required.")

    config = load_and_validate_system_config(args.expert_config)
    if config["system"] != "franka":
        parser.error("scripts/mujoco_policy.py supports 'franka' scenes only.")
    initialize_ompl(config["ompl_seed"])
    if args.tolerance_overrides:
        config = validate_system_config({**config, **ast.literal_eval(args.tolerance_overrides)})

    dyn = SystemFactory.create(config["system"], config)
    assert isinstance(dyn, FrankaSystem)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    controller: RolloutController
    if args.expert:
        controller = PlannerRolloutAdapter(PlannerFactory.create(config["expert"], dyn, config))
    else:
        policy_type = args.policy_type or checkpoint_policy_type(args.model_dir)
        controller = PolicyRolloutAdapter(
            load_policy(
                policy_type,
                args.model_dir,
                dyn,
                config,
                device,
                policy_config=args.policy_config,
            )
        )
    ctrl_cfg = PdControllerConfig(use_inverse_dynamics_ff=not args.no_feedforward)
    mj_sim = MujocoPdSimulator(
        dyn,
        interpolator=create_interpolator(args.interpolator),
        controller_config=ctrl_cfg,
    )
    seeds = [int(s) for s in ast.literal_eval(args.seeds)]
    action_noise_seed = default_action_noise_seed_for_config(config)

    results: list[MujocoRolloutResult] = []
    baseline_goal = dyn.goal.copy()
    for seed in seeds:
        dyn.set_goal(baseline_goal)
        init_state = sample_initial_state(dyn, seed)
        res = run_mujoco_rollout(
            dyn,
            mj_sim,
            controller,
            init_state,
            seed,
            args.num_steps,
            torch.device(args.device),
            action_noise_seed=action_noise_seed,
            kinematic_replay=args.kinematic_replay,
            continue_on_collision=args.continue_on_collision,
        )
        results.append(res)
        surf = res.surface
        surf_msg = (
            f" | strict={surf.within_tolerance} st={surf.mean_standoff_mm:.2f}/{surf.max_standoff_mm:.2f}mm "
            f"ti={surf.mean_tilt_deg:.2f}/{surf.max_tilt_deg:.2f}deg"
            if surf is not None
            else ""
        )
        phys = res.physics
        kin_col_msg = (
            f" kin_col={res.kin_collision_steps}({res.first_kin_collision})"
            if res.kin_collision_steps > 0
            else f" kin_col={res.kin_collision_steps}"
        )
        cup_msg = (
            f" | cup={'DROPPED' if phys.cup_dropped else 'OK'}(slip={1000.0 * phys.max_cup_slip_m:.1f}mm "
            f"tilt={phys.max_cup_tilt_deg:.1f}deg)"
            if phys.has_cup
            else ""
        )
        print(
            f"seed={res.seed}: {res.outcome}{' (' + res.detail + ')' if res.detail else ''} steps={res.steps} | "
            f"pos={100.0 * res.pos_error_m:.2f}cm rot={res.rot_error_rad:.3f}rad vel={res.max_speed_rad_s:.3f}"
            f"{surf_msg} | track_rms={phys.rms_joint_tracking_error_rad:.4f}rad max={phys.max_joint_tracking_error_rad:.4f}rad | "
            f"tau={100.0 * phys.peak_torque_utilization:.1f}% dtau={100.0 * phys.peak_torque_rate_utilization:.1f}% | "
            f"contacts obs={phys.obstacle_contact_substeps}({phys.max_obstacle_force_n:.1f}N) "
            f"surf={phys.surface_contact_substeps}({phys.max_surface_force_n:.1f}N){kin_col_msg}{cup_msg}",
            flush=True,
        )

    if len(results) > 1:
        n = len(results)
        reached = sum(r.outcome == "reached" for r in results)
        strict = sum(r.outcome == "reached" and r.surface is not None and r.surface.within_tolerance for r in results)
        kin_col_eps = sum(r.kin_collision_steps > 0 for r in results)
        phys_col_eps = sum(
            (r.physics.obstacle_contact_substeps + r.physics.surface_contact_substeps) > 0 for r in results
        )
        cup_eps = [r for r in results if r.physics.has_cup]
        cup_summary = (
            f", cup_ok={sum(not r.physics.cup_dropped for r in cup_eps)}/{len(cup_eps)}"
            if cup_eps
            else ""
        )
        print(
            f"Aggregate ({n} seeds, mode={'kinematic' if args.kinematic_replay else args.interpolator}): "
            f"reached={reached}/{n}, strict={strict}/{n}, kin_col_eps={kin_col_eps}/{n}, phys_col_eps={phys_col_eps}/{n}"
            f"{cup_summary}, "
            f"mean_steps={np.mean([r.steps for r in results]):.1f}, "
            f"mean_rms_track={np.mean([r.physics.rms_joint_tracking_error_rad for r in results]):.4f}rad, "
            f"max_torque={100.0 * max(r.physics.peak_torque_utilization for r in results):.1f}%",
            flush=True,
        )

    if args.viewer and not args.no_viewer:
        _play_rollouts_in_viewer(dyn, mj_sim, results, args.speed)


if __name__ == "__main__":
    main()
