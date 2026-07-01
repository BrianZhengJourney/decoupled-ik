"""Interactive YAM decoupled-IK demo.

Launches the MuJoCo viewer with the YAM arm and a green mocap "target" box.
Ctrl + right-drag the box (translate) / Ctrl + left-drag (rotate) and the
arm tracks it in real time through the same decoupled IK the VR-teleop kit
uses — one solve() step per frame, warm-started from the current qpos,
exactly as the teleop loop runs it (just with the mocap standing in for the
VR controller).

Run (needs a display — run on your Mac/desktop, not headless):
    python viewer_demo.py

Watch the orange sphere (j4_anchor, the wrist-invariant position target) and
the arm. Drag the box near a joint limit / full stretch to feel the adaptive
damping and the per-joint velocity cap keep motion bounded.
"""

from __future__ import annotations

import time
import numpy as np
import mujoco
import mujoco.viewer

from yam_ik.decoupled_ik import DecoupledIKSolver
from yam_ik.yam_model import build_yam_model_with_sites, DEFAULT_Q_REST


def main() -> None:
    # Viewer model: YAM + draggable mocap target.
    model, data = build_yam_model_with_sites(with_mocap_target=True)

    # IK solver keeps its OWN internal model/data (tool0 + j4_anchor only);
    # we just feed it targets and the current qpos as the seed — same as teleop.
    solver = DecoupledIKSolver(max_dq_per_joint=[0.02] * 6)  # ~4 rad/s @ 200 Hz

    tool0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tool0")
    mocap_id = model.body_mocapid[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target")
    ]

    # Start at the rest pose; place the mocap target on the current tool0 pose
    # so nothing jumps on the first frame.
    data.qpos[:6] = DEFAULT_Q_REST
    data.qpos[6:8] = 0.0
    mujoco.mj_forward(model, data)
    data.mocap_pos[mocap_id] = data.site_xpos[tool0]
    q0 = np.zeros(4)
    mujoco.mju_mat2Quat(q0, data.site_xmat[tool0])
    data.mocap_quat[mocap_id] = q0

    print("YAM decoupled-IK viewer. Ctrl+right-drag the green box to move the arm.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            t0 = time.perf_counter()

            target_pos = data.mocap_pos[mocap_id].copy()
            target_quat = data.mocap_quat[mocap_id].copy()

            qseed = data.qpos[:6].copy()
            q_new = solver.solve(target_pos, target_quat, qseed)
            data.qpos[:6] = q_new
            # kinematic teleop: no dynamics, just refresh FK for rendering.
            mujoco.mj_forward(model, data)
            viewer.sync()

            # pace ~200 Hz to match the real teleop IK rate
            dt = 1.0 / 200.0 - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
