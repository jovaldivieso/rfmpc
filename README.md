# rfmpc

**Riemannian Flow Matching Model Predictive Control (RFMPC)** — imitation learning of OMPL and surface-constrained time-optimal trajectory generation experts on the Franka FR3 arm with Euclidean and Riemannian flow-matching policies over chunks of joint positions (`flow`, `maniflow`, `surfacesafeflow`, `obstaclemaniflow`), trained with DAgger.

The system is the 7-joint FR3 arm (the gripper is fixed geometry), modelled as a kinematic triple integrator per joint (jerk as the plant's input) with the TCP pose as the goal. The policy outputs joint positions, like SafeFlowMPC: a safety projection (or, without one, a tracking within the limits) turns them into the jerks. It is conditioned directly on the goal pose as seen from the end effector, where the arm's body is and the history of its last positions, with no observation encoder and no velocity or acceleration.

## Setup (macOS)

```bash
git clone <repo-url>
git submodule update --init third_party/franka_description
git submodule update --init --depth 1 --no-checkout third_party/mujoco_menagerie
git -C third_party/mujoco_menagerie sparse-checkout init --cone
git -C third_party/mujoco_menagerie sparse-checkout set franka_fr3 franka_emika_panda
git -C third_party/mujoco_menagerie checkout

python3.13 -m venv venv                     # OMPL's wheels do not support Python 3.14 yet
venv/bin/pip install -r requirements.txt
venv/bin/python -c "import pinocchio, ompl, mujoco; print(pinocchio.__version__, mujoco.__version__)"
```

Pinocchio (the `pin` wheel, with `eigenpy` and `coal`), OMPL, and MuJoCo all come from PyPI, so nothing is needed from Homebrew. Using `--no-checkout` with `sparse-checkout` on `third_party/mujoco_menagerie` downloads and checks out only the Franka FR3 and hand assets instead of the full multi-robot menagerie. All commands below run from the repo root.

[acados](https://docs.acados.org/), the solver of the safety projection, is the submodule `third_party/acados`, pinned to the commit the results were produced with. It is built in place (its own `.gitignore` covers the build outputs) and its Python interface is installed into the venv:

```bash
git submodule update --init --recursive third_party/acados   # acados and its own submodules (HPIPM, BLASFEO, qpOASES, ...)
cmake -S third_party/acados -B third_party/acados/build -DACADOS_WITH_QPOASES=ON -DACADOS_SILENT=ON   # silent: no message per failed QP
cmake --build third_party/acados/build --target install -j8   # into third_party/acados/lib and include
venv/bin/pip install -e third_party/acados/interfaces/acados_template
```

The projection finds acados in the submodule by itself (`planning/projector/acados_kinematic_graph.py` sets `ACADOS_SOURCE_DIR` and loads acados' libraries), so this repo's code needs no environment variables, also when an IDE runs the venv's Python without activating it. acados' own examples and scripts do need them; appended to the venv's activate script once (`DYLD_LIBRARY_PATH` on macOS, `LD_LIBRARY_PATH` on Linux), they are set on every activation:

```bash
cat >> venv/bin/activate <<'EOF'
export ACADOS_SOURCE_DIR=<repo>/third_party/acados
export DYLD_LIBRARY_PATH=$DYLD_LIBRARY_PATH:$ACADOS_SOURCE_DIR/lib
EOF
```

with `<repo>` the absolute path of the repo. `acados_template` requires `casadi<=3.8.1`, which `requirements.txt` satisfies. The first solver acados builds downloads its template renderer (`third_party/acados/bin/t_renderer`). The projection's generated and compiled solvers are kept in `.acados_cache/` (one per problem size, built once, see `AcadosKinematicGraph`); acados' examples write theirs (`c_generated_code/`, `codegen_*/`, `acados_ocp*.json`) into the working directory. `.gitignore` excludes all of them.

If DAgger prints `Class AVFFrameReceiver is implemented in both ...` warnings, `torchcodec` is installed in the venv: it and PyAV each load their own copy of ffmpeg's libavdevice. This repo's datasets have no videos, so `requirements.txt` leaves `torchcodec` out (LeRobot then decodes with PyAV); remove it with `venv/bin/pip uninstall torchcodec`.

## Systems

Both systems inherit from the abstract `TripleIntegratorBase` (`systems/dynamics/triple_integrator_base.py`: the plant, limits, goal and tolerances, start sampling, and what the planners need of a system: the path-planning box, the goal configuration and the bounding spheres) and hold a `SphereCollisionModel` (`systems/collision/sphere_collision_model.py`, `system.collision`: the obstacles, the sphere collision check and the linearized half-spaces, built on the system's bounding spheres). Each axis/joint is a kinematic 3rd-order triple integrator (`q' = q + v dt + a dt^2/2 + j dt^3/6`, `v' = v + a dt + j dt^2/2`, `a' = a + j dt`), assuming a low-level trajectory-tracking controller underneath. For the Franka FR3 (`systems/franka/franka_system.py`) the URDF is expanded at runtime from [third_party/franka_description](third_party/franka_description) via `xacro` and Pinocchio, with the two finger joints locked open (`pin.buildReducedModel`).

| System (`system`) | Class | State `x` (`nx`) | Goal `g` (`goal_dim`) | Simulator Obs `o = [g, x]` (`obs_dim`) | Policy Input / Dataset Features | Policy Output |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`franka`** | `FrankaSystem` (7-DoF FR3) | `[q, v, a]` (**21**) | Target TCP pose `[p, R]` in base frame (**12**) | `[g, x]` (**33**) | Conditioning (**151-D** with a history of 10):<br>- `observation.environment_state` (**81**): `[T_tcp^-1 T_goal (12), centers of the 23 bounding spheres in the base frame (69)]`<br>- `observation.history` (**70**): the last 10 joint positions, the current one last<br>Also stored: `observation.state` (**21**): `[q, v, a]`, for the projection | Chunk `(H, 7)` of joint positions (the next `H` control periods), flattened to `(H * 7,)` in dataset `action`; the jerks `u = j` (**7**) come from the projection |
| **`triple_integrator`** | `PointMassSystem` ($d$-D point mass, default $d=2$) | `[p, v, a]` (**3d**, default **6**) | Target position `g` (**d**, default **2**) | `[g, x]` (**4d**, default **8**) | Conditioning:<br>- `observation.environment_state` (**d**): `g - p`<br>- `observation.history` (**10 d**)<br>Also stored: `observation.state` (**3d**) | Chunk `(H, d)` of positions, flattened to `(H * d,)` in dataset `action` |

## Core file structure

```text
rfmpc/
├── systems/
│   ├── system_simulator.py             # SystemSimulator: the plant, goal, observations and the policy's view of them
│   ├── system_factory.py               # SystemFactory: registry of the systems the config chooses from
│   ├── c_kernel_loader.py              # On-demand cached C99 shared-library compiler and loader
│   ├── configuration_error.py          # ConfigurationError exception
│   ├── config_fields.py                # Config field readers and validators
│   ├── collision/                      # Generic spherical obstacle collision checking and free-space linearization
│   │   ├── free_space_sets.py          # FreeSpaceSets: convex free-space set around a bounding sphere step
│   │   └── sphere_collision_model.py   # SphereCollisionModel: obstacle checks and linearized free-space half-spaces
│   ├── dynamics/                       # Triple-integrator limits, discrete matrices, abstract base, and point-mass plant
│   │   ├── plant_limits.py             # PlantLimits: dimension and kinematic box limits dataclass
│   │   ├── discrete_integrator.py      # Exact piecewise-constant jerk triple-integrator matrices
│   │   ├── triple_integrator_base.py   # TripleIntegratorBase: the shared triple-integrator core
│   │   └── point_mass_system.py        # PointMassSystem: toy triple-integrator system
│   ├── franka/                         # Franka FR3 kinematics, model, config, and IK samplers
│   │   ├── franka_system.py            # FrankaSystem: 7-joint FR3 plant, dataset schema, start and goal sampling
│   │   ├── franka_config.py            # Franka FR3 constants and config field validation
│   │   ├── franka_model.py             # Pinocchio FR3 URDF model builder and SafeFlowMPC limits
│   │   ├── franka_kinematics.py        # FrankaKinematics: CasADi TCP forward kinematics, bounding spheres, and box-constrained SE(3) LM IK
│   │   ├── box_qp.py                   # Primal active-set SPD box-constrained QP solver
│   │   ├── collision_spheres.py        # Bounding spheres fitted to the collision meshes
│   │   ├── pose_sampler.py             # PoseSampler abstract IK pose sampler
│   │   ├── workspace_sampler.py        # WorkspaceSampler: free-space TCP box and uniform solid-angle hand sampler
│   │   └── surface_sampler.py          # SurfaceSampler: surface standoff manifold IK sampler
│   ├── manifolds/                      # Task-constraint & surface manifold geometries and factory
│   │   ├── task_constraint.py          # TaskConstraint: abstract m-D TCP equality constraint base interface
│   │   ├── upright_constraint.py       # UprightConstraint: m = 2 half-angle upright TCP-axis equality constraint
│   │   ├── surface_model.py            # SurfaceModel (m = 3): standoff + tilt Weingarten residual/Jacobian logic
│   │   ├── plane_surface.py            # PlaneSurface: rectangular planar patch geometry and geodesic interpolation
│   │   ├── sink_surface.py             # SinkSurface: concave open-top superellipsoid basin geometry and shell clearance
│   │   ├── sink_surface_kernel.py      # C99 evaluation kernels for SinkSurface constraints, Jacobians, and clearances
│   │   ├── sphere_surface.py           # SphereSurface: sphere/spherical cap geometry, parallel-transport basis, SLERP
│   │   ├── task_constraint_factory.py  # TaskConstraintFactory: registry and validator for task-constraint manifold models
│   ├── mujoco/                         # 1 kHz torque-controlled MuJoCo physics evaluation backend
│   │   ├── franka_mujoco_builder.py    # FrankaMujocoBuilder: FR3 armature, torque/rate limits, hand meshes, hollow sink shell
│   │   ├── reference_interpolator.py   # ZOH-jerk and cubic-spline 10 Hz -> 1 kHz joint reference interpolators
│   │   └── mujoco_pd_simulator.py      # MujocoPdSimulator: gravity/Coriolis-compensated PD + M(q)qdd_ref feedforward & contact logging
│   └── rollout/                        # Episode runtime helpers for DAgger, evaluation, and visualization
│       ├── position_history.py         # PositionHistory: rolling history of last joint positions
│       ├── rollout_termination_tracker.py  # RolloutTerminationTracker: ends rollout after done_hold_steps
│       ├── initial_state_utils.py      # Initial/goal-state parsing and normalization
│       └── seed_utils.py               # Seed defaults and deterministic rollout seeding
├── planning/
│   ├── config.py                       # Validation and normalized YAML loading of the expert config
│   ├── plan.py                         # Plan immutable output dataclass
│   ├── planner_solve_error.py          # PlannerSolveError exception
│   ├── planner.py                      # Abstract Planner interface and goal_configuration(s) helpers
│   ├── planner_factory.py              # PlannerFactory registry of experts
│   ├── planners/                       # Path-tracking planner and waypoint generators
│   │   ├── expert_config.py            # ExpertConfig typed expert settings
│   │   ├── path_generator.py           # PathGenerator ABC with shared obstacle/body-clearance safe_prefix
│   │   ├── ompl_path_generator.py      # OmplPathGenerator RRT-Connect template base (subclasses PathGenerator) and initialize_ompl
│   │   ├── constrained_ompl_path_generator.py  # ConstrainedOmplPathGenerator(OmplPathGenerator) on TaskConstraint
│   │   ├── kinetic_geodesic_smoother.py        # KineticGeodesicSmoother: variational discrete kinetic geodesic optimizer on (M_obs, M(q))
│   │   ├── surface_path_generator.py   # SurfacePathGenerator(PathGenerator) geodesic-IK strategy
│   │   └── path_tracking_planner.py    # PathTrackingPlanner unified expert parameterized by PathGenerator
│   ├── projector/                      # Acados MPC safety & surface projection filter
│   │   ├── projection_config.py        # ProjectionConfig typed projector settings
│   │   ├── linearization_strategy.py   # LinearizationStrategy: ReferenceLinearization vs. Theorem-2 FeasibleCandidateLinearization
│   │   ├── refinement_criterion.py     # RefinementCriterion: LinearizedSlackOnlyCriterion vs. BufferedObstacleCriterion
│   │   ├── surface_constraints.py      # First-order surface manifold and arm-body clearance linearization
│   │   ├── surface_acados_kinematic_graph.py  # SurfaceAcadosKinematicGraph: acados OCP graph adding TCP surface rows
│   │   ├── surface_trajectory_projector.py    # SurfaceTrajectoryProjector: MPC safety + surface filter (expert & surface-projected variants)
│   │   ├── graph_solution.py           # GraphSolution result tuple
│   │   ├── tracking_cost.py            # TrackingCost weights tuple
│   │   ├── acados_kinematic_graph.py   # AcadosKinematicGraph solver (acados + HPIPM), lazy acados loader and file-locked solver cache
│   │   ├── projection.py               # Projection result tuple
│   │   └── trajectory_projector.py     # TrajectoryProjector MPC safety filter with Theorem-2 fallbacks
│   └── timing/                         # 3rd-order C² path geometry, TOPP solver, and receding-horizon lookahead
│       ├── path_geometry.py            # PathGeometry protocol for C² joint-space paths
│       ├── blended_path.py             # BlendedPath piecewise line + cubic B-spline corner blend geometry (with its LineSegment, CubicBlendSegment)
│       ├── spline_path.py              # SplinePath C² cubic spline geometry
│       ├── trajectory_error.py         # TrajectoryError exception
│       ├── topp3_nlp.py                # Parametric CasADi/IPOPT 3rd-order TOPP NLP builder and quintic profile inversion
│       ├── timed_path.py               # TimedPath 3rd-order jerk-limited TOPP solver (CasADi/IPOPT)
│       └── timed_path_progress.py      # TimedPathProgress: moving-start tangential projection and 1-D lookahead LP
├── learning/
│   ├── action_policy.py                # ActionPolicy abstract base class
│   ├── policy_spec.py                  # PolicySpec dataclass
│   ├── policy_variant.py               # PolicyVariant axes (manifold, safety filter, surface projector, obstacle manifold)
│   ├── policy_factory.py               # PolicyFactory registry building all four policy variants
│   ├── config_loaders.py               # YAML and policy configuration loaders
│   ├── checkpoint_loader.py            # DAgger checkpoint loading and observation/action schema validation
│   ├── config/                         # Policy + DAgger schedule configs (flow, maniflow, surfacesafeflow, obstaclemaniflow)
│   ├── flow/                           # FlowConfig, UnetConfig, FlowPolicy, SafeFlowMPCPolicy, FlowVelocityNet, TemporalUnet, FlowTrainingPreparer, SafePathStrategy (EuclideanChordPathStrategy, RiemannianGeodesicPathStrategy), SafeSource, SafePairs, GeodesicSlopeCache, GeodesicTargetLoader, PooledPairs, ConditionalSamples, PooledConditionalSamples
│   ├── manifolds/                      # EmbeddedManifold, EuclideanManifold, SurfaceConstraintManifold, ObstacleSurfaceManifold, ObstacleGeodesicSolver, ObstacleClearanceModel, ObstacleSqpProjector, MetricQpSolver, ClosestPointProjector, MetricClosestPointProjector, ManifoldRestorer, RiemannianLbfgsMemory, LinearizedBoxProjector, ManifoldTangentProjector, DiscreteGeodesicSolver, GeodesicLbfgsDirection, GeodesicInterpolator (pchip_cone, linear), TrajectoryMetric & MetricFactor family (euclidean, sobolev, mass_matrix, sobolev_mass), TorchSerialChainKinematics, TorchSerialChainInertia, SerialChainKernel, ManifoldFactory
│   ├── data_utils.py                   # LeRobot dataset formatting and random batch sampling
│   ├── dagger/                         # DAgger trainer, rollout collector/evaluator, dataset repository, checkpoints, EMA
│   └── train_dagger.py                 # CLI: parses args, builds DaggerConfig, runs DaggerTrainer
├── scripts/
│   ├── config/                         # Expert configs (free space, obstacles, table, window/sphere/sink wipe, upright transport)
│   ├── evaluate_policy.py              # Expert vs policy rollouts and metrics
│   ├── evaluation_reporting.py         # Evaluation metric aggregation, console summary, and .npz trajectory saving
│   ├── analyze_failures.py             # Evaluation replay and failure-mode diagnostics
│   ├── meshcat_expert.py               # Expert check before DAgger: random rollouts, statistics, Meshcat playback
│   ├── meshcat_utils.py                # Shared Meshcat drawing helpers
│   ├── meshcat_dataset.py              # Dataset episodes (and their labelled plans) played back in Meshcat
│   ├── meshcat_policy.py               # A checkpoint's closed-loop rollout in Meshcat, next to the expert's plan
│   └── mujoco_policy.py                # Closed-loop 1 kHz MuJoCo PD + spline physics evaluation & interactive viewer (policy or --expert)
├── test/                               # Unit tests only
└── third_party/
    ├── acados                          # Submodule (built in place, see Setup)
    ├── franka_description              # Submodule
    └── mujoco_menagerie                # Submodule (sparse checkout: franka_fr3, franka_emika_panda; see Setup)
```

Policy types (`model.policy_type` in a `learning/config/` policy config): `flow` (Euclidean conditional flow matching on $\mathbb{R}^{Hn}$), `maniflow` (Riemannian conditional flow matching on the implicit surface manifold `SurfaceConstraintManifold`), `surfacesafeflow` (Euclidean flow wrapped in `SurfaceTrajectoryProjector` enforcing limits, obstacles, arm-body clearance, and TCP surface equalities), and `obstaclemaniflow` (`ObstacleSurfaceManifold` enforcing all geometric constraints—surface equalities, joint limits, obstacle clearances, and arm-body clearances—inside the Riemannian flow via SCP convex-polytope discrete geodesics and obstacle SQP retraction, paired with obstacle-aware `TrajectoryProjector` for triple-integrator dynamics, limits, linearized collision free-space sets, and terminal rest without linearized TCP equality rows). All four variants share identical `TemporalUnet` parameter trees, so any checkpoint can be cross-evaluated as another variant with `evaluate_policy --policy-type`.

Under `model.flow`, configs additionally accept: `trajectory_metric` (`euclidean`, `sobolev`, `mass_matrix`, `sobolev_mass`), `sobolev_alpha`, and `geodesic_interpolation` (`pchip_cone` tangent-cone cubic Hermite spline or `linear`).

What the policies do, following SafeFlowMPC:

- **Flow network**: SafeFlowMPC's temporal U-Net (`TemporalUnet`, the same outputs as `safe_flow_mpc/Models/models.py` for the same weights, without its unused attention layers): a 1D convolution over the chunk's horizon with the joint positions as channels, `dim` 32 and `dim_mults` (1, 2, 4, 8) (about 4 M parameters), every residual block conditioned on the sum of an embedding of the flow time and of the observation `[goal in the TCP frame, bounding-sphere centers, history of the last positions]`: the policy is not conditioned on the velocity and acceleration of the arm (`observation.state`), which are noisy to learn from; the safety projection reads them. `prediction_horizon` has to be divisible by `2 ** (len(dim_mults) - 1)`.
- **The chunk**: the flow runs over the joint positions of the next `prediction_horizon` control periods (row k is the configuration k + 1 periods ahead), normalized by half the range of each joint (`TripleIntegratorBase.position_scale`) against the unit noise prior; the jerks are what the safety projection (or, for a `flow` / `maniflow` policy, tracking within the limits) returns for the final chunk, as in SafeFlowMPC where the filter computes the jerks.
- **Flow training**: rectified flow matching `x_t = t x_1 + (1 - t) x_0` against Gaussian noise (or discrete variational geodesics / `pchip_cone` splines on Riemannian manifolds), with the flow time drawn as `t = 1 - Beta(1.5, 1)` (more samples near the noisy end), Euler integration of the velocity network at inference, and an **exponential moving average (EMA)** of the weights (`ema <- 0.995 ema + 0.005 weights` after every optimizer step), which is what the DAgger rollouts, evaluation, and saved `ema_model_state_dict` use (`evaluate_policy.py` prefers it over `model_state_dict`).
- **Execution**: the policy is asked once every `execution_horizon` control periods (`model.execution_horizon`, at most the `prediction_horizon`) and the first `execution_horizon` jerks of the chunk it selects are executed one after the other, as Diffusion Policy executes half of its predicted chunk (Chi et al., 2025). The jerks come from one plan, so they stay within its safe horizon; the warm start of the projection and the initial chunk of the next tick shift by `execution_horizon` control periods (`tick_steps` of the projector). DAgger collection draws the expert-or-policy mix once per block (`expert_mixing_beta`) and the expert labels every step.
- **Safe prior** (`surfacesafeflow` / `obstaclemaniflow` policy types, SafeFlowMPC Sec. II-B): the source distribution of the flow is the distribution over safe chunks, as a projected policy starts its integration on the safe set. Every row starts the flow from a safe source chunk of its state and learns towards a safe target; `flow` / `maniflow` runs train from Gaussian / local-tangent noise towards the same projected, 3rd-order jerk-feasible expert chunks (`projection.positions`), closing the target-distribution gap. A two-stage workflow pretrains an unprojected policy (`flow` / `maniflow`) and fine-tunes with `--init-checkpoint` in the projected mode. A source is a chunk of jerks drawn uniformly within the jerk limits (`klimits`) and rolled out from the state, made safe by the safety projection (`SafeSource`); when `prediction_horizon == horizon`, the stored expert label is already a projected, limit-satisfying, collision-/surface-safe trajectory (`projection.positions`), so `SafeSource(reuse_safe_targets=True)` verifies exact triple-integrator feasibility (including `float32` dataset quantization tolerance) and safety constraints and reuses it directly as the target without double-projection (falling back to `make_safe` otherwise). The flow learns along the safe/geodesic path selected by `SafePathStrategy`: for `surfacesafeflow`, 11 chord points whose violating points are projected by `SurfaceTrajectoryProjector`; for `obstaclemaniflow`, discrete variational geodesics computed directly on `ObstacleSurfaceManifold` using chord/base homotopy-coherent min-energy initialization, SCP local convex free-space polytopes (`project_local_polytope`), and `pchip_cone` cubic Hermite interpolation (`ObstacleGeodesicSolver`, verifying clearance at sampled knots). A frame whose source, target, or geodesic has no safe plan is left out of training. The paths are cached in `safe_pairs.npz` inside the dataset folder (split over `num_workers` processes).
- **Safe inference** (`surfacesafeflow` / `obstaclemaniflow`): after every Euler step, the proposed chunk of positions is projected by the variant's `TrajectoryProjector`: `SurfaceTrajectoryProjector` (acados SQP-RTI with HPIPM) enforces triple-integrator dynamics, box limits, linearized sphere free-space sets, arm-body surface clearance, and linearized TCP surface equalities for `surfacesafeflow`; `TrajectoryProjector` enforces triple-integrator dynamics, joint/velocity/acceleration/jerk limits, linearized sphere free-space sets (and arm-body clearance when present), and soft terminal rest for `obstaclemaniflow` without TCP equality rows in acados. Both policy projectors use `FeasibleCandidateLinearization` (Theorem 2 step 2: collision rows built along the shifted previous safe plan, with buffered-obstacle refinement on the policy side only). In 1 kHz MuJoCo evaluation, policy observations read the measured plant state while the safety filter's `x_0` and spline tracker reference use the continuous planned state (SafeFlowMPC Eq. 10 & Eq. 12, re-seeded if tracking error exceeds `0.02 rad`). If a projection fails, it falls back to the last plan that still validates (at the start of an episode, holding still) and ends the episode after `max_consecutive_fallbacks` ticks (`PlannerSolveError`). Integration starts from the previous tick's safe positions shifted by `execution_horizon` periods (or on the first tick from the projection of the arm coasting at zero jerk).

### Toy system: `triple_integrator`

Set `system: triple_integrator` in the expert config (`scripts/config/triple_integrator_config.yaml` with `learning/config/triple_integrator_flow_config.yaml`) to calibrate the pipeline on a point mass before running on the arm:

```bash
venv/bin/python learning/train_dagger.py --experiment-name toy_flow \
  --expert-config scripts/config/triple_integrator_config.yaml \
  --policy-config learning/config/triple_integrator_flow_config.yaml
```

`scripts.meshcat_policy` also plays a point-mass checkpoint (pass `--expert-config scripts/config/triple_integrator_config.yaml`).

### Expert config (`scripts/config/franka_table_config.yaml`)

The expert config holds the system and planner parameters, validated through [planning/config.py](planning/config.py) (the system's own fields by the system class, `validate_config`) (unknown keys, wrong types and impossible values are rejected before anything runs):

- `dt`, `expert`: the expert planner, a name of the registry in [planning/planner_factory.py](planning/planner_factory.py) (`PlannerFactory`): `ompl_casadi`; a new planner is one more entry
- `horizon`: the rows of positions the expert plans per state (DAgger labels a state with the first `prediction_horizon` of them, so it must not exceed this)
- OMPL path and timing (`ExpertConfig`): `ompl_timeout`, `ompl_candidates`, `ompl_seed`, `replan_distance`, `progress_window`, `path_velocity_scale`, `path_acceleration_scale`, `path_jerk_scale`, `path_max_deviation`, see below
- projector (`ProjectionConfig`, read by `TrajectoryProjector`, defaults in `planning/projector/projection_config.py`): `projection_velocity_weight`, `projection_acceleration_weight`, `projection_jerk_weight`, `terminal_velocity_weight`, `max_consecutive_fallbacks`
- arm: `max_acceleration` and `max_jerk` (each a scalar or 7 per-joint limits; the joint position and velocity limits come from the description)
- tolerances: `pos_tol` [m, TCP to goal position], `rot_tol` [rad, TCP orientation to goal orientation], `vel_tol` [rad/s] (what counts as "reached the goal pose and at rest"), `done_hold_steps`
- `obstacles`: static spherical obstacles in the world frame, a list of `position` and `radius` [m] (see "Obstacles")
- sampling: `min_start_goal_distance` [m, TCP to goal position], `goal` (a pose: position and a row-major rotation matrix, 12 numbers) / `randomize_goal` (omit `goal` to randomize it every episode), `initial_state_seed`, `action_noise_seed`. A start (at rest) and a goal are drawn anywhere in front of the arm (a TCP box x 0.2–0.8, y ±0.6, z 0.1–0.8 m, the hand between pointing forward and pointing down). A start is the configuration of a pose, a goal a pose, both found by inverse kinematics from up to 6 random configurations (the first valid solution is taken, so a pose is reached in different configurations from one draw to the next), inside the joint margins, with the TCP in the box and free of obstacles. The expert's OMPL paths keep the TCP in the same box all the way (a configuration whose TCP is outside it is invalid for the planner, with no margin), so a wall across the workspace cannot be bypassed over or around it; the learner and the safety projection are not constrained by the box, only the data collected from the expert shows it the way. `scripts/config/franka_table_config.yaml` is a table of 18 spheres, too wide for the arm to go down at its sides. `scripts/config/franka_passage_config.yaml` is a wall of 30 spheres in the plane y = 0 across the x range of the workspace box (from 0.2 m in front of the base), with a 0.235 m high slot (z 0.38–0.615 m) between a lower block and an upper block up to the top of the workspace (z 0.885 m), after the narrow passage of the SafeFlowMPC paper. `scripts/config/franka_window_config.yaml` is the same wall turned to face the arm (61 spheres in the plane x = 0.5 m across the y range of the box), with a column at each end carrying the upper block, so the slot is a 0.94 m wide window (y ±0.47 m).

**The expert** (`expert: ompl_casadi`, `PathTrackingPlanner` + `OmplPathGenerator`; `surface_casadi`, `PathTrackingPlanner` + `SurfacePathGenerator`; or `constrained_ompl_casadi`, `PathTrackingPlanner` + `ConstrainedOmplPathGenerator`). For a goal, `OmplPathGenerator` plans an RRT-Connect path to a multi-goal `GoalStates` set combining a local warm-started IK solution near `q_start` (preserving its nullspace basin) with cached diverse valid IK solutions (inside the joint limits, collision-free, simplified to a few waypoints, deterministic given `ompl_seed`), `ConstrainedOmplPathGenerator` runs `ob.ProjectedStateSpace` + `og.RRTConnect` directly on an attached `TaskConstraint` (`m = 2` `UprightConstraint` or `m = 3` `SurfaceModel`) and minimizes discrete joint kinetic energy under `M(q)` on $\mathcal{M}_{\mathrm{obs}}$ via `KineticGeodesicSmoother` (trying deterministic projected chords first on clear homotopies before falling back to smoothed RRTConnect candidates) prior to `SplinePath`, and `SurfacePathGenerator` generates a smooth geodesic pose sequence on `simulator.surface` lifted via continuous warm-started IK (`FrankaKinematics.follow_pose`). The path is parameterized as an exact $C^2$ geometric curve — `BlendedPath` with symmetric cubic B-spline corner blends within `path_max_deviation` rad for sparse OMPL polylines, or `SplinePath` (`CubicSpline`) for dense smooth surface waypoints — and timed by 3rd-order jerk-limited TOPP (`TimedPath` in `planning/timing/timed_path.py`, CasADi/IPOPT) within `path_velocity_scale`, `path_acceleration_scale`, and `path_jerk_scale` of the joint limits, projecting nonzero initial `(v, a)` onto the path tangent on replans (`TimedPathProgress` in `planning/timing/timed_path_progress.py`). At every control tick, `TimedPathProgress.reference` runs a fast 1-D discrete triple-integrator receding-horizon lookahead LP (`scipy.optimize.linprog` HiGHS) from the arm's actual state `(s*, s_dot_act, s_ddot_act)` against the backward braking velocity ceiling. Outside the goal set, the expert tracks the pure TOPP reference (and inside the goal pose tolerance holds the local IK configuration so `TrajectoryProjector` brakes smoothly to rest without planning a new path), trimming obstacle-penetrating prefixes before calling `TrajectoryProjector`. Importantly, **all policies (`flow`, `maniflow`, `surfacesafeflow`, `obstaclemaniflow`) are labelled with the safe, 3rd-order jerk-feasible `projection.positions`**, ensuring every stored label already satisfies triple-integrator dynamics, joint/velocity/acceleration/jerk limits, obstacle clearance, and surface constraints. Steps where `TrajectoryProjector` falls back to an earlier plan (`is_fallback=True`) are still executed to steer the rollout, but are skipped from DAgger dataset recording (`skipped_fallback_frames`).

### Obstacles

The obstacles are static spheres. The arm is covered by bounding spheres fitted to its collision meshes (`systems/franka/collision_spheres.py`: the meshes are split recursively along their principal axis until a minimal enclosing ball has a radius of at most 8 cm, so the hand and the fingers are covered too). Everything that plans or filters keeps these spheres clear of the obstacles: the projector as the free-space sets of BoundPlanner (`systems/collision/free_space_sets.py`, Eq. 1 and 13): at every node each sphere gets at most 4 half-spaces that touch the obstacles (inflated by the sphere radius and a 5 mm buffer) nearest to the step the sphere makes into that node, skipping obstacles an earlier half-space already excludes, so the rows per node do not grow with the obstacles; they are linearized in the joints along the `LinearizationStrategy` trajectory (`ReferenceLinearization` along `q_ref` for the expert, `FeasibleCandidateLinearization` along the shifted previous safe plan with buffered-obstacle SQP refinement for the policy filter: `n^T J_s(q_lin) q >= b`) with a slack per sphere and node (shared by its half-spaces) penalized by 1e3 per meter plus 1 per square meter, and a solution that penetrates an obstacle or has a slack above 1 mm is linearized again within the same sets and, if still rejected, counts as a failed solve; OMPL uses the sphere check as its validity check. The evaluation counts a collision as a touch of the real collision meshes with an obstacle, which the spheres cover; the DAgger collection does not check for collisions, but no label penetrates an obstacle (the expert's plan is trimmed at the first row at which a bounding sphere does). The policy does not observe the obstacles: they act through the expert's labels and the projector, so one checkpoint can be evaluated with any `obstacles` list. The QP has one slack per sphere and node, and the half-spaces per sphere are capped, so it does not grow with the obstacles.

### Training and curriculum config (`learning/config/`)

`learning/train_dagger.py`'s `--policy-config` points at a YAML file with a `model:` block (`policy_type`, `flow.num_inference_steps`, `flow.history_length`, `safeflow.init`, `prediction_horizon`, `execution_horizon`, `unet.dim` / `unet.dim_mults`) and a `training:` block with the DAgger schedule (rounds, `trajectories_per_iteration`, `target_epochs_per_round`, `expert_beta_per_iteration`, `num_workers`, action noise, evaluation, `tolerance_overrides` / `eval_tolerance_overrides`, optional `workspace_bounds`, `initial_states` / `goal_states` / `training_curriculum`). Every `training:` key has a matching `--flag` that overrides it for a single run (`train_dagger.py --help`).

A `training_curriculum` entry per round is `random` (random starts and goals in the workspace) or `config` (the explicit `initial_states` / `goal_states`); without a curriculum every round is `random`. After every round `training_summary.yaml` has, under `coverage`, how far the starts of the first 50 evaluation episodes are from the dataset: the median and 90th percentile of the distance of their observation (the goal in the TCP frame, the sphere centers and the history of positions) to the nearest observation of the dataset, in standard deviations of each component, and `far_fraction`, the share of the starts farther than the 90th percentile of that distance for the first observations of the dataset's own episodes to the other episodes.

The training recipe is SafeFlowMPC's: AdamW (`learning_rate` 1e-4, weight decay 1e-7), `batch_size` 1024, a cosine decay of the learning rate in every round over twice the round's steps down to 1e-7 (half a period, restarted each round) and an EMA of 0.995.

The `learning/config/franka_*.yaml` files differ in `policy_type` and the expert mixing schedule (`expert_beta_per_iteration`, either a single value broadcast across all rounds or one value per round).

## Pipeline

### Train

```bash
venv/bin/python learning/train_dagger.py \
  --experiment-name franka_flow \
  --expert-config scripts/config/franka_table_config.yaml \
  --policy-config learning/config/franka_flow_config.yaml
```

Fresh-start DAgger collects its own expert-labelled rollouts, so no offline dataset is needed (`--dagger-iterations 0` with `--repo-id`/`--dataset-root` trains offline on an existing dataset). The dataset is written to `data/lerobot_dataset_franka_dagger_<timestamp>` (LeRobot format: `observation.environment_state` = `[T_tcp^-1 T_goal (12), bounding-sphere centers in the base frame (69)]` (81; the goal pose in the TCP frame, no goal joint configuration since inverse kinematics is the experts' privilege, and where the arm's own body is, from forward kinematics, so the policy can relate it to fixed obstacles it does not observe), `observation.history` = the last `flow.history_length` joint positions, the current one last (70 for 10), `observation.state` = `[q, v, a]` (21; what the projection starts from, not a conditioning of the policy), `action` = the expert's planned joint positions of the next `prediction_horizon` control periods, `prediction_horizon x 7` flattened). Checkpoints land in `outputs/train_dagger/<experiment-name>/` as `flow_dagger_checkpoint.pt` (latest) and one `flow_dagger_iter_NNN.pt` per round, next to `training_summary.yaml` (per-round success rates and the wall-clock seconds of the round's phases under `timing_seconds` (the collection, the training, every evaluation by policy type, the coverage measurement and the whole round), and the mean wall-clock time of a policy call over the evaluation (`eval_mean_inference_ms`; the pool's workers run side by side, so it is a little more than a call alone takes), the evaluation collision / timeout / solve-failure breakdown, the collection's attempted, discarded and truncated episodes, expert planner failures and policy-solve fallbacks, and the expert's own counters in `expert_statistics` / `total_expert_statistics`: `ompl_paths`, `ompl_replans`, `blocked_replans`, `ompl_path_failures`, `trimmed_labels`, `goal_labels`) and copies of the configs and run arguments.

A smoke test of the whole loop (collection, dataset, training, evaluation, checkpoints) that takes about a minute, with `--policy-config` set to either policy; it leaves a throwaway dataset in `data/` and checkpoints in `outputs/train_dagger/smoke/`:

```bash
venv/bin/python learning/train_dagger.py --experiment-name smoke \
  --expert-config scripts/config/franka_table_config.yaml \
  --policy-config learning/config/franka_flow_config.yaml \
  --dagger-iterations 2 --trajectories-per-iteration 6 6 --steps-per-trajectory 30 \
  --target-epochs-per-round 1 --eval-episodes 3 --eval-steps 30 --expert-beta-per-iteration 1.0 0.5 \
  --batch-size 64 --max-train-steps 20
```

The expert's own counters in `expert_statistics` / `total_expert_statistics` record `ompl_paths` (or `surface_paths`), `ompl_replans` (or `surface_replans`), `blocked_replans`, `ompl_path_failures` (or `surface_path_failures`), `trimmed_labels`, and `goal_labels`. Each `aggregation_failures` block also tracks `skipped_fallback_frames` alongside `attempted_episodes`, `discarded_episodes`, `truncated_episodes`, `planner_failures`, and `policy_solve_fallbacks`.

Each round executes a mix of expert and learner actions (`expert_beta_per_iteration`) and labels every non-fallback visited state with the expert's safe, projected plan (`projection.positions`). An episode whose expert planner fails to solve (`planner_failures`) ends there and keeps the states it labeled before (`truncated_episodes`); one that fails at its very first state (or whose every step used a fallback plan) has none and is dropped and retried from a fresh start and goal (`discarded_episodes`), at most `3 x trajectories_per_iteration` attempts per round. The round summary counts the failures by the solver's error under `expert_failure_causes`. Nothing else ends or drops an episode: a learner that collides keeps going, and the expert labels the states it reaches. A policy solve that fails (`surfacesafeflow` / `obstaclemaniflow`) executes the expert's action of that step instead (`policy_solve_fallbacks`).

### MuJoCo Physics Evaluation (`1 kHz` PD + Spline)

```bash
venv/bin/mjpython -m scripts.mujoco_policy \
  --model-dir outputs/train_dagger/franka_obstaclemaniflow_sink_wipe_v1/dagger_checkpoint.pt \
  --expert-config outputs/train_dagger/franka_obstaclemaniflow_sink_wipe_v1/expert_config.yaml \
  --policy-config outputs/train_dagger/franka_obstaclemaniflow_sink_wipe_v1/policy_config.yaml \
  --interpolator cubic_spline --seeds "[0, 1, 2, 3, 4]" --num-steps 200 --viewer
```

Uses the `franka_fr3` MuJoCo model with FR3 reflected rotor armature, torque (`87 / 12 N·m`) and torque-rate (`1000 N·m/s`) limits, attached Panda hand meshes, and hollow convex-shell sink walls (`systems/mujoco/`), logging joint tracking error, torque/rate utilization, and physical obstacle/surface contact forces (`mj_contactForce`). Pass `--no-viewer` for headless benchmarks or `--kinematic-replay` to replay without dynamics/friction. DAgger post-round evaluation for `FrankaSystem` also runs through this 1 kHz MuJoCo plant with `cubic_spline` interpolation (`learning/dagger/evaluation_plant.py`), failing episodes on real rigid-body contacts (`collision`) or dropped cups (`cup_drop`) while ignoring conservative virtual `dyn.collides` checks. DAgger rollout collection remains kinematic.

### Evaluate

```bash
venv/bin/python -m scripts.evaluate_policy \
  --model-dir outputs/train_dagger/franka_flow/flow_dagger_checkpoint.pt \
  --expert-config scripts/config/franka_obstacles_config.yaml \
  --num-steps 200 --seeds "[0, 1, 2, 3, 4]" \
  --tolerance-overrides '{"pos_tol": 0.02, "rot_tol": 0.30, "vel_tol": 0.1}' \
  [--output-path outputs/eval.npz]
```

`evaluate_policy` and `meshcat_policy` share their options (`--model-dir`, `--policy-type`, `--expert-config`, `--policy-config`, `--seeds`, `--num-steps`, `--tolerance-overrides`, `--device`, with the same defaults), so a rollout looked at in Meshcat can be evaluated with the same command line. It rolls out the expert and the policy from the same seeded start and goal and reports the success rate, the collision / timeout / solve-failure rates, steps, the final error, and the solve times of the expert and the policy. `--policy-type` is the checkpoint's own by default; pass `flow`, `maniflow`, `surfacesafeflow`, or `obstaclemaniflow` to evaluate it as another variant.

### Check the expert, visualize

Run the expert check before a DAgger run: it samples starts and goals like the collection does, prints per rollout whether the goal was reached, the final error, and how smooth the jerks are (`jerkiness` = mean change of the normalized jerk per step, `at jerk limit` = share of steps on the limit), then plays all rollouts in Meshcat with their TCP paths (green = reached, orange = not). `--no-viewer` prints the statistics only; `--tolerance-overrides`, `--action-noise-std` and `--seeds` mirror the training options.

```bash
venv/bin/python -m scripts.meshcat_expert --num-traj 10   # expert on 10 seeded random start/goal pairs
venv/bin/python -m scripts.meshcat_dataset --root data/lerobot_dataset_franka_dagger_<timestamp> \
  --first --episodes 10 --show-plan   # the first 10 episodes with the expert's labelled plan of every frame
venv/bin/python -m scripts.meshcat_policy --model-dir outputs/train_dagger/<name>/flow_dagger_checkpoint.pt \
  --seeds "[10000, 10001]" --show-expert   # a policy rollout next to the expert's plan from the same states
```

`meshcat_dataset` prints a table per episode first (frames, final error, share of frames at rest, share of "stay" labels, i.e. a labelled plan whose motion stays within 0.05 rad of the current configuration) and takes `--indices "[0, 5, 8]"` or random episodes (`--seed`); `--no-viewer` stops after the table. It reads the parquet files directly, so it also works on a dataset a DAgger run is still writing to (unfinished files are skipped). `meshcat_policy` runs the checkpoint closed loop from seeded starts, draws the motion of the policy's action chunk (cyan) and, with `--show-expert`, of the expert's plan from the same state (green), both integrated from the current state, and prints the outcome of each rollout; `--no-viewer` prints only the outcomes.

`meshcat_policy --show-collision-geometry` draws the bounding spheres on the robot (translucent blue). `--show-workspace` (all three viewers) draws the box of TCP positions the starts and goals are sampled in, as purple edges. Meshcat opens at `http://127.0.0.1:7001/static/`; the small red ball marks the goal TCP position (and, for datasets, the blue dot the start), the translucent red spheres are the obstacles.

## Notes

- Every projection is a convex acados/HPIPM solve with the linear triple-integrator dynamics, box constraints on joint positions, velocities, accelerations and jerks and the linearized free-space half-spaces, and DAgger rollout collection and evaluation parallelize across episodes via `num_workers`.

## Tests

```bash
venv/bin/python -m unittest discover -s test -t . -v
```

The tests cover the safe sources (`reuse_safe_targets` zero-double-projection and fallback), the execution of blocks of jerks, the 3rd-order C² time-optimal trajectory generation (`BlendedPath` cubic B-spline blends, `SplinePath`, limits, rest-to-rest, moving starts, overspeed recovery, random paths), the state-aware lookahead and experts (OMPL and surface paths, timing, progress, label trimming, the blend into the goal pose, moving replanning), the DAgger episode collection (including multiprocessing, fallback-frame skipping, and dropped/truncated episodes), the policies (flow-time sampling, EMA, flow initialization, manifold conditioning), the config loaders, the projectors (position tracking, surface and dynamics projections, feasibility, fallback logic), and check the arm-specific pieces against references: forward kinematics and the plant's triple-integrator step and its limits.
