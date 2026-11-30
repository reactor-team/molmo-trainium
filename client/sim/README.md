# Closed-loop simulation validation

Drives MolmoAct2-BimanualYAM closed-loop in an internal MuJoCo bimanual-YAM physics sim
(the `praxis-sim` harness) to validate the port end-to-end when the real-robot tester is
unavailable. **No model code is touched** — this is a sim driver + a joint-control env
extension + a `YamPolicy` adapter. See [`../../docs/benchmarking.md`](../../docs/benchmarking.md)
for results and framing.

## Files

- `yam_joint_env.py` — `YamJointEnv(YamEnv)`: adds `step_joints(qpos(2,6), grips(2))` (direct
  absolute-joint control, mirrors stock `YamEnv.step` minus DLS-IK), `joint_state()` (14-D qpos
  in checkpoint order), `joint_limits()`.
- `molmo_policy.py` — `MolmoYamPolicy`: `YamPolicy` adapter (reset/act). 3 sim views →
  top/left/right, 14-state from qpos, task caption → prompt, monotonic `executed_step`, calls the
  the GPU policy's `predict` → `[30,14]`.
- `drive_molmo_yam.py` — closed loop (1 row = 1 tick @ 15 Hz, replan every `exec_horizon=24` rows),
  `--replay-smoke` (GATE 3), full rollout (GATE 4) with mp4 + per-call parity `.npz`.
- `gate1_align.py` — model-free convention diff (sim joints/limits/HOME/cameras vs
  `yam_dual_molmoact2` norm_stats).
- `gate5_replay.py` — replays recorded per-call sim obs through `molmoact_rt.engine`
  (`mode=reference|neuron`, seed 0) for port parity.

## Environment

Two pieces must coexist in one process: `praxis-sim` (torch-free: mujoco, gymnasium, numpy) and
molmo (torch + transformers). Install `praxis-sim` into the model venv and **render on a different
GPU than the model** (`MUJOCO_EGL_DEVICE_ID != CUDA_VISIBLE_DEVICES`) or frames come back black.

```
CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=3 \
  python client/sim/drive_molmo_yam.py --tasks screwdriver_in_bin,cup_by_coaster,block_tower --seeds 2
```

## Caveat

praxis-sim ships no real-cell `rig_profile`, so scene textures/lighting are synthetic while camera
geometry is ZED-X-calibrated → the sim is **visually OOD** for molmo. Low sim success is expected
OOD behavior and is kept separate from port fidelity (which is measured by GATE 5).
