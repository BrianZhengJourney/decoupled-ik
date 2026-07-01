# YAM decoupled-IK (MuJoCo)

Port of the [vr-teleop-kit](https://github.com/Dream-Machines-Robotics/vr-teleop-kit)
decoupled inverse kinematics (from the "机器人操作 VR 遥操作整套系统搭建" writeup)
onto the **I2RT YAM** 6-DoF arm, running in MuJoCo.

The IK math (`yam_ik/decoupled_ik.py`) is a byte-for-byte copy of the
original solver — joints 1-3 solve position (damped least squares against a
wrist-invariant anchor), joints 4-6 solve orientation, with adaptive damping
near singularities, an antipode gate, and a per-joint velocity cap. Only two
things were changed for YAM:

1. **Model hook** (`yam_ik/yam_model.py`) — loads the YAM MJCF (DeepMind
   menagerie, via `robot_descriptions`) and adds the two sites the solver
   needs:
   - `tool0` — EE target frame (mirrors YAM's built-in `grasp_site` on
     `link_6`).
   - `j4_anchor` — position-task anchor on `link_3`, 10 cm past joint-4's
     pivot. Upstream of joint 4 ⇒ wrist-invariant, which is what absorbs
     YAM's ~7.4 cm wrist offset.
2. **Retuned defaults** — `q_rest = [0, 1.2, 1.2, 0, 0, 0]` (elbow-up), and
   `w0 = 0.015` (YAM's position-Jacobian determinant is ~10× smaller than
   DK1's, so DK1's `w0=0.05` would over-damp).

## Setup

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install "mujoco>=3.2" "numpy>=1.26" robot_descriptions
```

The YAM MJCF auto-downloads (menagerie clone) on first run and caches under
`~/.cache/robot_descriptions/`.

## Run

```bash
python test_ik.py       # headless round-trip + boundary tests
python viewer_demo.py   # interactive: Ctrl+right-drag the green box, arm tracks it
```

## Adapting further

- **Real teleop:** the solver is exactly what `BiQuestTeleoperator` calls in
  the kit. To wire YAM into the full VR stack, point the kit's IK factory at
  `DecoupledIKSolver` from this package (same `solve(target_pos,
  target_quat, qpos_seed)` signature) and keep the relay/pose-mapping layers
  unchanged.
- **Tool frame:** `tool0` is aligned with `link_6` (identity quat). If your
  gripper's working frame differs, set `TOOL0_QUAT` in `yam_model.py`.
- **Tuning knobs** (constructor args, see the docstring in
  `decoupled_ik.py`): `w0`, `lam_pos`, `mu` (position sub-solve);
  `w0_rot`, `lam_rot`, `rot_err_hold` (wrist); `max_dq_per_joint` (velocity
  cap). YAM `BIG`/`Ultra` variants have different link lengths — re-run the
  probe and re-check `w0` and `J4_ANCHOR_POS`.
