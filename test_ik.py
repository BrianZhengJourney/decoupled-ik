"""YAM decoupled-IK round-trip + boundary tests (headless, no viewer).

For each ground-truth qpos: FK -> take (pos, quat) as the IK target ->
iterate solve() from the rest seed -> measure residual position/orientation
error at the tool0 site. A near-spherical-wrist arm with the j4_anchor
position task should converge to sub-mm / sub-degree on reachable targets;
YAM's ~7.4 cm wrist offset shows up as a small residual position error when
the commanded orientation differs a lot from the seed (expected, and what
the operator's visual loop closes on the real robot).

Run:  python test_ik.py
"""

from __future__ import annotations

import numpy as np
import mujoco

from yam_ik.decoupled_ik import DecoupledIKSolver, _quat_wxyz_to_R
from yam_ik.yam_model import DEFAULT_Q_REST


def pose_from_q(solver: DecoupledIKSolver, q6: np.ndarray):
    pos, quat = solver.fk(np.r_[q6, 0.0, 0.0])
    return pos, quat


def rot_err_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra @ Rb.T) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def main() -> None:
    solver = DecoupledIKSolver(max_dq_per_joint=[0.08] * 6)
    seed = np.r_[DEFAULT_Q_REST, 0.0, 0.0]

    lo, hi = solver.joint_limits[:, 0], solver.joint_limits[:, 1]
    print(f"YAM arm joint limits (rad):")
    for i in range(6):
        print(f"  joint{i+1}: [{lo[i]:+.3f}, {hi[i]:+.3f}]")
    print(f"rest seed (joints 1-6): {np.round(DEFAULT_Q_REST, 3)}\n")

    targets = [
        ("rest (identity)",   DEFAULT_Q_REST.copy()),
        ("small perturb",     DEFAULT_Q_REST + np.array([0.2, -0.1, 0.15, 0.1, 0.1, 0.1])),
        ("reach forward",     np.array([0.0, 0.9, 0.7, 0.0, 0.6, 0.0])),
        ("yaw + wrist",       np.array([0.5, 1.3, 1.1, -0.3, 0.4, 0.5])),
        ("across body",       np.array([-0.8, 1.5, 1.0, 0.6, -0.5, 0.4])),
        ("wrist heavy",       np.array([0.1, 1.2, 1.2, 1.2, 0.9, -1.5])),
    ]

    print(f"{'target':20s} | iters | pos_err | rot_err | final Δq(seed)")
    print("-" * 72)
    n_iter = 150
    all_ok = True
    for label, q_gt in targets:
        q_gt = np.clip(q_gt, lo, hi)
        t_pos, t_quat = pose_from_q(solver, q_gt)
        cur = seed.copy()
        for _ in range(n_iter):
            cur[:6] = solver.solve(t_pos, t_quat, cur)
        a_pos, a_quat = solver.fk(cur)
        pe = np.linalg.norm(a_pos - t_pos) * 1000.0
        re = rot_err_deg(_quat_wxyz_to_R(a_quat), _quat_wxyz_to_R(t_quat))
        dq = np.linalg.norm(cur[:6] - seed[:6])
        # reachable targets should track well; the wrist-offset residual keeps
        # pos error a touch above zero on big-reorientation targets.
        ok = pe < 20.0 and re < 2.0
        all_ok &= ok
        flag = "ok" if ok else "HIGH"
        print(f"{label:20s} | {n_iter:5d} | {pe:5.1f}mm | {re:5.2f}° | {dq:5.2f}  [{flag}]")

    print("\n--- boundary safety (must return finite qpos, never crash) ---")
    far = solver.solve(np.array([3.0, 0.0, 0.5]), np.array([1.0, 0, 0, 0]), seed)
    print(f"  far-out-of-reach: finite={np.all(np.isfinite(far))}  "
          f"limit_pressure={solver.last_limit_pressure:.3f}")
    # near a wrist singularity (joint5 at its limit)
    q_sing = np.array([0.0, 1.2, 1.2, 0.0, hi[4] - 1e-3, 0.0])
    sp, sq = pose_from_q(solver, q_sing)
    out = solver.solve(sp, sq, seed)
    print(f"  wrist-limit target: finite={np.all(np.isfinite(out))}  "
          f"gimbal_prox={solver.last_wrist_gimbal_proximity:.3f}")

    print(f"\nRESULT: {'ALL TRACKING TESTS OK' if all_ok else 'SOME TARGETS HIGH — retune'}")


if __name__ == "__main__":
    main()
