# Closed-loop simulation validation

Drives MolmoAct2-BimanualYAM closed-loop in a MuJoCo bimanual-YAM physics sim (the public
`praxis-sim` harness) to validate the port end-to-end when the real-robot tester is
unavailable. **No model code is touched** — this is a sim driver + a joint-control env
extension + a `YamPolicy` adapter. See [`../../docs/benchmarking.md`](../../docs/benchmarking.md)
for results and framing.

> **What runs externally.** `drive_neuron_yam.py` (the Neuron engine in the loop) and
> `gate1_align.py` need only the public `praxis-sim` package below plus this repo.
> `drive_molmo_yam.py` and `gate5_replay.py` are **internal parity tooling**: the former loads
> a non-public GPU policy wrapper (`policy_impl`, via `MOLMO_GPU_CODE`) and the latter replays
> the per-call `.npz` that only `drive_molmo_yam.py` produces. They are kept for reference and
> are **not runnable from this repo alone.**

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
molmo (torch + transformers). `praxis-sim` is **public** — install the `praxis_sim` package from
the open-source praxis repo into the model venv:

```sh
pip install "praxis-sim @ git+https://github.com/reactor-team/praxis-1-oss-upstream.git#subdirectory=packages/praxis-sim"
```

**Render on a different GPU than the model** (`MUJOCO_EGL_DEVICE_ID != CUDA_VISIBLE_DEVICES`) or
frames come back black. The Neuron-in-loop driver (runnable from this repo) is:

```sh
CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=3 \
  python client/sim/drive_neuron_yam.py --tasks screwdriver_in_bin,cup_by_coaster,block_tower --seeds 2
```

## LIBERO eval (`libero_eval.py`)

`libero_eval.py` runs the `allenai/MolmoAct2-LIBERO` (Franka single-arm) checkpoint closed-loop
through the public LIBERO simulator. It reads two paths under the repo root, both
git-ignored (you populate them):

- **`.gate_libero_ckpt/`** — the LIBERO checkpoint. Download it here:
  ```sh
  hf download allenai/MolmoAct2-LIBERO --local-dir .gate_libero_ckpt
  ```
- **`.gate_libero_src/`** *(optional)* — a local clone/checkout of LIBERO, added to
  `sys.path`. Only needed if you do not `pip install` LIBERO into the environment:
  ```sh
  git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git .gate_libero_src
  ```
  Otherwise install LIBERO + robosuite + mujoco (see the commented block in
  [`../../molmoact/requirements.txt`](../../molmoact/requirements.txt)).

`--mode reference` runs on CPU anywhere; `--mode neuron` needs a Neuron host (the Neuron SDK
is imported only in that mode).

## Caveat

praxis-sim ships no real-cell `rig_profile`, so scene textures/lighting are synthetic while camera
geometry is ZED-X-calibrated → the sim is **visually OOD** for molmo. Low sim success is expected
OOD behavior and is kept separate from port fidelity (which is measured by GATE 5).
