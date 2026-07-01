"""MuJoCo model construction for the I2RT YAM arm (decoupled-IK adapter).

This is the YAM analogue of vr-teleop-kit's `ik/model.py`. It loads the
YAM MJCF (from the DeepMind menagerie, via `robot_descriptions`) and
decorates it with the two named sites the decoupled IK pipeline needs:

  tool0      — the end-effector target frame. YAM already ships a
               `grasp_site` on `link_6` at (0, 0, 0.1347); we mirror it
               under the name the solver expects. Orientation is left
               aligned with link_6 (identity) — fine for a self-consistent
               IK round-trip; for real teleop you calibrate the controller
               frame to whatever this frame is.
  j4_anchor  — the position-task anchor. Placed on `link_3` (upstream of
               joint 4 → fully wrist-invariant) and offset 10 cm past
               joint 4's pivot along the link_3→link_4 direction, so the
               anchor stays off the joint-1 axis at folded poses. This is
               what lets pure wrist rotations leave joints 1-3 at rest
               despite YAM's ~7.4 cm wrist offset.

Joint layout (verified from the compiled model):
  qpos[0:6] = joint1..joint6 (arm), qpos[6:8] = gripper fingers.
  So joints 1-3 = dofs 0-2 (position sub-task), joints 4-6 = dofs 3-5
  (orientation sub-task) — exactly the split the solver assumes, because
  the gripper joints come last.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np


# --- tool0: mirror YAM's built-in grasp_site on link_6 ---------------------
TOOL0_BODY = "link_6"
TOOL0_POS = [0.0, 0.0, 0.1347]      # == grasp_site offset in the menagerie MJCF
TOOL0_QUAT = [1.0, 0.0, 0.0, 0.0]   # aligned with link_6 frame

# --- j4_anchor: on link_3, 10 cm past joint-4's pivot ----------------------
# Joint-4 pivot in link_3's frame is just link_4's body_pos (the child-body
# origin), read straight from the model: (-0.245, -0.060, 0). |.| = 0.2522 m.
J4_BODY = "link_3"
_J4_PIVOT = np.array([-0.245, -0.060, 0.0])
_J4_UNIT = _J4_PIVOT / np.linalg.norm(_J4_PIVOT)
J4_ANCHOR_POS = (_J4_PIVOT + 0.10 * _J4_UNIT).tolist()   # ~(-0.3421, -0.0838, 0)

# Elbow-up rest pose (joints 1-3). Chosen for good position manipulability
# (w_pos = |det J_pos| ≈ 0.052 here vs ≈ 0.004 at the qpos=0 singularity).
DEFAULT_Q_REST = np.array([0.0, 1.2, 1.2, 0.0, 0.0, 0.0])


def resolve_yam_mjcf(explicit: str | Path | None = None) -> str:
    """Path to the YAM MJCF. Explicit arg wins; otherwise pull the menagerie
    model through robot_descriptions (downloads/caches on first use)."""
    if explicit is not None:
        p = Path(explicit).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"YAM MJCF not found at {p}")
        return str(p)
    from robot_descriptions import yam_mj_description
    return str(yam_mj_description.MJCF_PATH)


def build_yam_model_with_sites(
    mjcf_path: str | Path | None = None,
    with_mocap_target: bool = False,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile the YAM model with tool0 + j4_anchor sites.

    with_mocap_target: also add a draggable green mocap box ("target") to the
    worldbody — used by viewer_demo.py as the IK goal. Ctrl+right-drag it in
    the MuJoCo viewer to command the arm.
    """
    spec = mujoco.MjSpec.from_file(resolve_yam_mjcf(mjcf_path))

    l6 = spec.body(TOOL0_BODY)
    if l6 is None:
        raise RuntimeError(f"body '{TOOL0_BODY}' not found in YAM MJCF")
    l6.add_site(name="tool0", pos=TOOL0_POS, quat=TOOL0_QUAT)

    l3 = spec.body(J4_BODY)
    if l3 is None:
        raise RuntimeError(f"body '{J4_BODY}' not found in YAM MJCF")
    l3.add_site(
        name="j4_anchor",
        pos=J4_ANCHOR_POS,
        size=[0.015, 0.0, 0.0],     # 1.5 cm sphere
        rgba=[1.0, 0.5, 0.0, 1.0],  # orange
    )

    if with_mocap_target:
        tgt = spec.worldbody.add_body(name="target", mocap=True,
                                      pos=[0.4, 0.0, 0.4])
        tgt.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.02, 0.02, 0.02],
            rgba=[0.0, 1.0, 0.0, 0.4],
            contype=0, conaffinity=0,   # visual only, no collisions
        )
        tgt.add_site(name="target_site", size=[0.01, 0, 0], rgba=[0, 1, 0, 1])

    model = spec.compile()
    return model, mujoco.MjData(model)
