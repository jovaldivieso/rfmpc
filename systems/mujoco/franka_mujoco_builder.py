"""Builds a dynamic MuJoCo FR3 + Franka hand + scene model matching ``FrankaSystem`` kinematics and inertias."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pinocchio as pin

from systems.franka.franka_model import FINGER_OPEN
from systems.franka.franka_system import FrankaSystem
from systems.manifolds.task_constraint import TaskConstraint

MENAGERIE_DIR = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
FR3_XML_PATH = MENAGERIE_DIR / "franka_fr3" / "fr3.xml"
PANDA_ASSETS_DIR = MENAGERIE_DIR / "franka_emika_panda" / "assets"

FR3_TORQUE_LIMITS = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0], dtype=float)
FR3_TORQUE_RATE_LIMITS = np.full(7, 1000.0, dtype=float)  # [N*m/s] official Franka torque-rate bound

HAND_POS = (0.0, 0.0, 0.107)
HAND_QUAT = (float(np.cos(-np.pi / 8.0)), 0.0, 0.0, float(np.sin(-np.pi / 8.0)))  # -pi/4 around z
HAND_MASS = 0.73
HAND_IPOS = (-0.01, 0.0, 0.03)
HAND_INERTIA = (0.001, 0.0025, 0.0017)
HAND_VISUAL_PARTS = (
    ("hand_0.obj", "white"),
    ("hand_1.obj", "black"),
    ("hand_2.obj", "black"),
    ("hand_3.obj", "white"),
    ("hand_4.obj", "white"),
)
FINGER_MASS = 0.015
FINGER_INERTIA = (2.375e-6, 2.375e-6, 7.5e-7)
FINGER_Z_OFFSET = 0.0584
FINGER_COLLISION_HALF_EXTENTS = (0.008, 0.008, 0.025)
FINGER_COLLISION_Z = 0.0834 - FINGER_Z_OFFSET
FINGER_VISUAL_PARTS = (("finger_0.obj", "white"), ("finger_1.obj", "black"))

TCP_POS_IN_HAND = (0.0, 0.0, 0.1034)
TCP_SITE_NAME = "fr3_hand_tcp"
GOAL_SITE_NAME = "goal_site"
TRAY_GEOM_NAME = "upright_tray_geom"
TRAY_TOP_SITE_NAME = "upright_tray_top"
TRAY_POS_IN_HAND = (0.011, 0.0, 0.095)
TRAY_HALF_EXTENTS = (0.003, 0.055, 0.048)
TRAY_MASS = 0.02
CUP_BODY_NAME = "upright_cup"
CUP_JOINT_NAME = "upright_cup_freejoint"
CUP_GEOM_NAME = "upright_cup_geom"
CUP_RADIUS = 0.028
CUP_HALF_HEIGHT = 0.045
CUP_MASS = 0.12
CUP_FRICTION = (0.65, 0.005, 0.0001)
CUP_SPAWN_CLEARANCE = 0.0002

DEFAULT_PHYSICS_DT = 0.001  # [s] 1 kHz physics integration step
ROBOT_COLLISION_GROUP = 3
VISUAL_GROUP = 2
OBSTACLE_GEOM_PREFIX = "obstacle_"
SURFACE_GEOM_PREFIX = "surface_"

SINK_VISUAL_LAT = 18
SINK_VISUAL_LON = 48
SINK_COLLISION_LAT = 8
SINK_COLLISION_LON = 24
SINK_THETA_MIN = 0.08  # [rad] polar cap covered by the flat floor tile
SINK_TILE_OVERLAP = 1.05
SINK_FLOOR_RADIUS_FRACTION = 0.25
PLANE_THICKNESS = 0.004


def _rotation_to_wxyz_quat(rot_mat: np.ndarray) -> list[float]:
    quat = pin.Quaternion(np.asarray(rot_mat, dtype=float))
    return [float(quat.w), float(quat.x), float(quat.y), float(quat.z)]


def _normalize(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        return vec / norm
    return fallback.copy()


class FrankaMujocoBuilder:
    """Builds dynamic MuJoCo models of the 7-DoF Franka FR3 arm matching ``FrankaSystem``.

    Loads ``fr3.xml`` from ``mujoco_menagerie``, replaces the built-in position servos with FR3 torque
    actuators, injects the official ``dynamics.yaml`` reflected rotor armature ``N^2 I_m``, attaches the
    Franka hand/fingers and ``fr3_hand_tcp`` site matching Pinocchio FK, and inserts obstacles plus
    surface collision geometry (with convex exterior tangent tiles for the concave ``SinkSurface`` so the
    basin interior remains strictly hollow).
    """

    @classmethod
    def build_model(
        cls,
        simulator: FrankaSystem,
        *,
        physics_dt: float = DEFAULT_PHYSICS_DT,
        use_dynamics_yaml_armature: bool = True,
        include_scene: bool = True,
    ) -> mujoco.MjModel:
        """Compile a MuJoCo ``MjModel`` configured for torque-controlled closed-loop evaluation."""
        spec = mujoco.MjSpec.from_file(str(FR3_XML_PATH))
        spec.option.timestep = float(physics_dt)
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

        if use_dynamics_yaml_armature:
            armatures = np.asarray(simulator.model.armature, dtype=float)
            for idx in range(simulator.n):
                joint = spec.joint(f"fr3_joint{idx + 1}")
                joint.armature = float(armatures[idx])

        for act in list(spec.actuators):
            spec.delete(act)
        for idx in range(simulator.n):
            lim = float(FR3_TORQUE_LIMITS[idx])
            act = spec.add_actuator(
                name=f"fr3_torque{idx + 1}",
                target=f"fr3_joint{idx + 1}",
                trntype=mujoco.mjtTrn.mjTRN_JOINT,
            )
            act.forcerange = [-lim, lim]
            act.ctrlrange = [-lim, lim]
            act.forcelimited = True
            act.ctrllimited = True

        cls._attach_franka_hand(spec)
        cls._add_environment_lights_and_floor(spec)
        if include_scene:
            cls._add_obstacles(spec, simulator.collision.obstacles)
            if simulator.surface is not None:
                if simulator.surface.has_body_clearance:
                    cls._add_surface(spec, simulator.surface)
                attachment = simulator.surface.mujoco_attachment
                if attachment is not None:
                    cls._add_attachment(spec, attachment)
        cls._add_goal_site(spec, simulator.goal)
        return spec.compile()

    _SURFACE_BUILDERS: dict[str, Callable[[mujoco.MjSpec, dict[str, Any]], None]] = {}
    _ATTACHMENT_BUILDERS: dict[str, Callable[[mujoco.MjSpec], None]] = {}

    @classmethod
    def register_surface_builder(
        cls, surface_type: str, builder: Callable[[mujoco.MjSpec, dict[str, Any]], None]
    ) -> None:
        """Register a MuJoCo surface geometry builder for ``mesh_spec['type'] == surface_type``."""
        cls._SURFACE_BUILDERS[surface_type] = builder

    @classmethod
    def register_attachment_builder(cls, attachment_key: str, builder: Callable[[mujoco.MjSpec], None]) -> None:
        """Register a MuJoCo end-effector attachment builder for ``TaskConstraint.mujoco_attachment``."""
        cls._ATTACHMENT_BUILDERS[attachment_key] = builder

    @classmethod
    def _add_attachment(cls, spec: mujoco.MjSpec, attachment_key: str) -> None:
        builder = cls._ATTACHMENT_BUILDERS.get(attachment_key)
        if builder is None:
            raise ValueError(f"Unsupported MuJoCo attachment '{attachment_key}'.")
        builder(spec)

    @classmethod
    def _attach_franka_hand(cls, spec: mujoco.MjSpec) -> None:
        link7 = spec.body("fr3_link7")
        hand = link7.add_body(name="fr3_hand", pos=list(HAND_POS), quat=list(HAND_QUAT))
        hand.mass = HAND_MASS
        hand.ipos = list(HAND_IPOS)
        hand.inertia = list(HAND_INERTIA)

        assets = PANDA_ASSETS_DIR.resolve()
        for idx, (filename, mat) in enumerate(HAND_VISUAL_PARTS):
            mesh_name = f"fr3_hand_vis_{idx}"
            spec.add_mesh(name=mesh_name, file=str(assets / filename))
            hand.add_geom(
                name=f"fr3_hand_visual_{idx}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh_name,
                material=mat,
                group=VISUAL_GROUP,
                contype=0,
                conaffinity=0,
            )

        spec.add_mesh(name="fr3_hand_coll", file=str(assets / "hand.stl"))
        hand.add_geom(
            name="fr3_hand_collision",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="fr3_hand_coll",
            group=ROBOT_COLLISION_GROUP,
            mass=0.0,
            contype=1,
            conaffinity=1,
        )

        for idx, (filename, _) in enumerate(FINGER_VISUAL_PARTS):
            spec.add_mesh(name=f"fr3_finger_vis_{idx}", file=str(assets / filename))

        finger_specs = (
            ("fr3_left_finger", [0.0, FINGER_OPEN, FINGER_Z_OFFSET], [1.0, 0.0, 0.0, 0.0]),
            ("fr3_right_finger", [0.0, -FINGER_OPEN, FINGER_Z_OFFSET], [0.0, 0.0, 0.0, 1.0]),
        )
        for fname, pos, quat in finger_specs:
            fbody = hand.add_body(name=fname, pos=pos, quat=quat)
            fbody.mass = FINGER_MASS
            fbody.ipos = [0.0, 0.0, 0.0]
            fbody.inertia = list(FINGER_INERTIA)
            for idx, (_, mat) in enumerate(FINGER_VISUAL_PARTS):
                fbody.add_geom(
                    name=f"{fname}_visual_{idx}",
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname=f"fr3_finger_vis_{idx}",
                    material=mat,
                    group=VISUAL_GROUP,
                    contype=0,
                    conaffinity=0,
                )
            fbody.add_geom(
                name=f"{fname}_collision",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=list(FINGER_COLLISION_HALF_EXTENTS),
                pos=[0.0, 0.0, FINGER_COLLISION_Z],
                group=ROBOT_COLLISION_GROUP,
                mass=0.0,
                contype=1,
                conaffinity=1,
            )

        tcp_site = hand.add_site(name=TCP_SITE_NAME, pos=list(TCP_POS_IN_HAND))
        tcp_site.size = [0.004, 0.004, 0.004]
        tcp_site.rgba = [0.1, 0.85, 0.95, 0.9]

    @staticmethod
    def _add_environment_lights_and_floor(spec: mujoco.MjSpec) -> None:
        spec.worldbody.add_light(pos=[0.5, -0.5, 1.8], dir=[-0.2, 0.2, -1.0], diffuse=[0.8, 0.8, 0.8])
        spec.worldbody.add_geom(
            name="visual_floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[2.0, 2.0, 0.1],
            pos=[0.0, 0.0, 0.0],
            rgba=[0.90, 0.91, 0.93, 1.0],
            group=VISUAL_GROUP,
            contype=2,
            conaffinity=2,
        )

    @staticmethod
    def _add_obstacles(spec: mujoco.MjSpec, obstacles: list[tuple[np.ndarray, float]]) -> None:
        for idx, (position, radius) in enumerate(obstacles):
            pos = np.asarray(position, dtype=float)[:3]
            spec.worldbody.add_geom(
                name=f"{OBSTACLE_GEOM_PREFIX}{idx}",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[float(radius), 0.0, 0.0],
                pos=pos.tolist(),
                rgba=[0.88, 0.20, 0.20, 0.80],
                contype=1,
                conaffinity=1,
            )

    @classmethod
    def _add_surface(cls, spec: mujoco.MjSpec, surface: TaskConstraint) -> None:
        mesh_spec = surface.build_mesh_spec()
        stype = mesh_spec["type"]
        builder = cls._SURFACE_BUILDERS.get(stype)
        if builder is None:
            raise ValueError(f"Unsupported surface type '{stype}' for MuJoCo scene construction.")
        builder(spec, mesh_spec)

    @staticmethod
    def build_plane_surface(spec: mujoco.MjSpec, mesh_spec: dict[str, Any]) -> None:
        center = np.asarray(mesh_spec["center"], dtype=float)
        normal = np.asarray(mesh_spec["normal"], dtype=float)
        u = np.asarray(mesh_spec["u"], dtype=float)
        v = np.asarray(mesh_spec["v"], dtype=float)
        width = float(mesh_spec["width"])
        height = float(mesh_spec["height"])
        pos = center - 0.5 * PLANE_THICKNESS * normal
        quat = _rotation_to_wxyz_quat(np.column_stack([u, v, normal]))
        spec.worldbody.add_geom(
            name=f"{SURFACE_GEOM_PREFIX}0",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.5 * width, 0.5 * height, 0.5 * PLANE_THICKNESS],
            pos=pos.tolist(),
            quat=quat,
            rgba=[0.38, 0.72, 1.0, 0.45],
            contype=1,
            conaffinity=1,
        )

    @staticmethod
    def build_sphere_surface(spec: mujoco.MjSpec, mesh_spec: dict[str, Any]) -> None:
        center = np.asarray(mesh_spec["center"], dtype=float)
        radius = float(mesh_spec["radius"])
        spec.worldbody.add_geom(
            name=f"{SURFACE_GEOM_PREFIX}0",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[radius, 0.0, 0.0],
            pos=center.tolist(),
            rgba=[0.38, 0.72, 1.0, 0.45],
            contype=1,
            conaffinity=1,
        )

    @staticmethod
    def build_sink_surface(spec: mujoco.MjSpec, mesh_spec: dict[str, Any]) -> None:
        surface_point_and_normal = mesh_spec["surface_point_and_normal"]
        wall_thickness = float(mesh_spec["wall_thickness"])
        # Visual bowl mesh (contype=0 so MuJoCo never convex-hulls the concave basin).
        thetas_v = np.linspace(0.0, 0.5 * np.pi, SINK_VISUAL_LAT)
        phis_v = np.linspace(0.0, 2.0 * np.pi, SINK_VISUAL_LON, endpoint=False)
        tt_v, pp_v = np.meshgrid(thetas_v, phis_v, indexing="ij")
        dirs_v = np.stack(
            [np.sin(tt_v) * np.cos(pp_v), np.sin(tt_v) * np.sin(pp_v), -np.cos(tt_v)], axis=-1
        ).reshape(-1, 3)
        verts, _ = surface_point_and_normal(dirs_v)
        faces: list[int] = []
        for i in range(SINK_VISUAL_LAT - 1):
            for j in range(SINK_VISUAL_LON):
                jn = (j + 1) % SINK_VISUAL_LON
                a, b = i * SINK_VISUAL_LON + j, i * SINK_VISUAL_LON + jn
                c, d = (i + 1) * SINK_VISUAL_LON + jn, (i + 1) * SINK_VISUAL_LON + j
                faces.extend([a, b, c, a, c, d, a, c, b, a, d, c])
        spec.add_mesh(name="sink_bowl_visual_mesh", uservert=verts.ravel().tolist(), userface=faces)
        spec.worldbody.add_geom(
            name="sink_bowl_visual",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="sink_bowl_visual_mesh",
            rgba=[0.38, 0.72, 1.0, 0.42],
            group=VISUAL_GROUP,
            contype=0,
            conaffinity=0,
        )

        # Collision shell: supporting exterior tangent boxes strictly outside the convex interior cavity.
        thetas = np.linspace(SINK_THETA_MIN, 0.5 * np.pi, SINK_COLLISION_LAT + 1)
        phis = np.linspace(0.0, 2.0 * np.pi, SINK_COLLISION_LON + 1)
        tile_idx = 0
        for i in range(SINK_COLLISION_LAT):
            t0, t1 = float(thetas[i]), float(thetas[i + 1])
            tm = 0.5 * (t0 + t1)
            for j in range(SINK_COLLISION_LON):
                p0, p1 = float(phis[j]), float(phis[j + 1])
                pm = 0.5 * (p0 + p1)
                mid_dir = np.array([np.sin(tm) * np.cos(pm), np.sin(tm) * np.sin(pm), -np.cos(tm)], dtype=float)
                p_mid, n_mid = surface_point_and_normal(mid_dir)
                corner_dirs = np.array(
                    [
                        [np.sin(t0) * np.cos(p0), np.sin(t0) * np.sin(p0), -np.cos(t0)],
                        [np.sin(t1) * np.cos(p0), np.sin(t1) * np.sin(p0), -np.cos(t1)],
                        [np.sin(t1) * np.cos(p1), np.sin(t1) * np.sin(p1), -np.cos(t1)],
                        [np.sin(t0) * np.cos(p1), np.sin(t0) * np.sin(p1), -np.cos(t0)],
                    ],
                    dtype=float,
                )
                corners, _ = surface_point_and_normal(corner_dirs)
                du_raw = np.array([np.cos(tm) * np.cos(pm), np.cos(tm) * np.sin(pm), np.sin(tm)], dtype=float)
                u_dir = _normalize(du_raw - float(np.dot(du_raw, n_mid)) * n_mid, np.array([1.0, 0.0, 0.0]))
                v_dir = _normalize(np.cross(n_mid, u_dir), np.array([0.0, 1.0, 0.0]))
                offsets = corners - p_mid[None, :]
                half_u = max(SINK_TILE_OVERLAP * float(np.abs(offsets @ u_dir).max()), 1e-3)
                half_v = max(SINK_TILE_OVERLAP * float(np.abs(offsets @ v_dir).max()), 1e-3)
                half_z = 0.5 * wall_thickness
                box_pos = p_mid - half_z * n_mid
                quat = _rotation_to_wxyz_quat(np.column_stack([u_dir, v_dir, n_mid]))
                spec.worldbody.add_geom(
                    name=f"{SURFACE_GEOM_PREFIX}{tile_idx}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[half_u, half_v, half_z],
                    pos=box_pos.tolist(),
                    quat=quat,
                    group=ROBOT_COLLISION_GROUP,
                    contype=1,
                    conaffinity=1,
                    rgba=[0.38, 0.72, 1.0, 0.15],
                )
                tile_idx += 1

        center = np.asarray(mesh_spec["center"], dtype=float)
        radii = np.asarray(mesh_spec["radii"], dtype=float)
        spec.worldbody.add_geom(
            name=f"{SURFACE_GEOM_PREFIX}{tile_idx}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[
                SINK_FLOOR_RADIUS_FRACTION * float(radii[0]),
                SINK_FLOOR_RADIUS_FRACTION * float(radii[1]),
                0.5 * wall_thickness,
            ],
            pos=[float(center[0]), float(center[1]), float(center[2] - radii[2] - 0.5 * wall_thickness)],
            group=ROBOT_COLLISION_GROUP,
            contype=1,
            conaffinity=1,
            rgba=[0.38, 0.72, 1.0, 0.15],
        )

    @staticmethod
    def build_upright_tray_and_cup(spec: mujoco.MjSpec) -> None:
        hand = spec.body("fr3_hand")
        hand.add_geom(
            name=TRAY_GEOM_NAME,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(TRAY_HALF_EXTENTS),
            pos=list(TRAY_POS_IN_HAND),
            mass=TRAY_MASS,
            friction=list(CUP_FRICTION),
            rgba=[0.22, 0.25, 0.30, 0.95],
            group=VISUAL_GROUP,
            contype=2,
            conaffinity=2,
        )
        tray_site = hand.add_site(
            name=TRAY_TOP_SITE_NAME,
            pos=[TRAY_POS_IN_HAND[0] + TRAY_HALF_EXTENTS[0], TRAY_POS_IN_HAND[1], TRAY_POS_IN_HAND[2]],
        )
        tray_site.size = [0.003, 0.003, 0.003]
        tray_site.rgba = [1.0, 0.65, 0.15, 0.9]

        cup = spec.worldbody.add_body(
            name=CUP_BODY_NAME,
            pos=[0.0, 0.0, 0.5],
        )
        cup.add_freejoint(name=CUP_JOINT_NAME)
        cup.add_geom(
            name=CUP_GEOM_NAME,
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[CUP_RADIUS, CUP_HALF_HEIGHT, 0.0],
            mass=CUP_MASS,
            friction=list(CUP_FRICTION),
            rgba=[0.18, 0.72, 0.96, 0.85],
            contype=2,
            conaffinity=3,
        )

    @staticmethod
    def _add_goal_site(spec: mujoco.MjSpec, goal: np.ndarray) -> None:
        goal_pos = np.asarray(goal, dtype=float)[:3].tolist()
        site = spec.worldbody.add_site(name=GOAL_SITE_NAME, pos=goal_pos)
        site.size = [0.012, 0.012, 0.012]
        site.rgba = [0.15, 0.90, 0.25, 0.85]


FrankaMujocoBuilder.register_surface_builder("plane", FrankaMujocoBuilder.build_plane_surface)
FrankaMujocoBuilder.register_surface_builder("sphere", FrankaMujocoBuilder.build_sphere_surface)
FrankaMujocoBuilder.register_surface_builder("sink", FrankaMujocoBuilder.build_sink_surface)
FrankaMujocoBuilder.register_attachment_builder("upright_cup", FrankaMujocoBuilder.build_upright_tray_and_cup)
