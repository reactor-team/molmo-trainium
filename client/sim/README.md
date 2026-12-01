# Closed-loop simulation validation

Drives MolmoAct2-BimanualYAM closed-loop in a MuJoCo bimanual-YAM physics sim (the public
`praxis-sim` harness) to validate the port end-to-end when the real-robot tester is
unavailable. **No model code is touched** — this is a sim driver + a joint-control env
extension + a `YamPolicy` adapter. See [`../../docs/benchmarking.md`](../../docs/benchmarking.md)
for results and framing.

> **What runs externally.** The files in this directory (`drive_neuron_yam.py`,
> `gate1_align.py`, `libero_eval.py`) need only the public packages below plus this repo. The
> internal parity tooling that loads a non-public GPU policy wrapper (`policy_impl`) and replays
> recorded episodes has been moved to [`internal/`](internal/) — it is kept as provenance and is
> **not runnable from this repo alone** (see [`internal/README.md`](internal/README.md)).

## Files (runnable)

- `yam_joint_env.py` — `YamJointEnv(YamEnv)`: adds `step_joints(qpos(2,6), grips(2))` (direct
  absolute-joint control, mirrors stock `YamEnv.step` minus DLS-IK), `joint_state()` (14-D qpos
  in checkpoint order), `joint_limits()`.
- `molmo_policy.py` — `MolmoYamPolicy`: `YamPolicy` adapter (reset/act). 3 sim views →
  top/left/right, 14-state from qpos, task caption → prompt, monotonic `executed_step`, calls the
  policy's `predict` → `[30,14]`.
- `drive_neuron_yam.py` — closed loop with the Neuron engine in the loop (GATE A1): render →
  Neuron `[30,14]` → `step_joints` → physics → next frame; mp4 + in-loop latency per episode.
- `gate1_align.py` — model-free convention diff (sim joints/limits/HOME/cameras vs
  `yam_dual_molmoact2` norm_stats).
- `render_util.py` — shared frame-composition + mp4 helpers (no torch / praxis_sim).
- `libero_eval.py` — `allenai/MolmoAct2-LIBERO` closed-loop through the public LIBERO sim.

## Files (internal, not runnable — see [`internal/`](internal/))

- `internal/drive_molmo_yam.py` — GPU-policy closed loop (GATE 3/4); needs `policy_impl`.
- `internal/gate5_replay.py` — port-parity replay of recorded GATE-4 `.npz`.
- `internal/gate4_summary.json` — recorded GATE-4 summary (provenance).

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
- **`.gate_libero_src/`** — a local clone of LIBERO, added to `sys.path`. Clone it, then
  **editable**-install it together with the two packages LIBERO imports but does not declare:
  ```sh
  git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git .gate_libero_src
  pip install -e .gate_libero_src bddl easydict
  ```
  Also install the sim stack (robosuite / mujoco / gym / imageio) from the commented block in
  [`../../molmoact/requirements.txt`](../../molmoact/requirements.txt). A plain *non-editable*
  `pip install git+...LIBERO.git` does **not** expose an importable `libero`, so use the clone
  above.

**Headless render + first-run.** On a box with no NVIDIA GL (e.g. a Trainium instance), render
through osmesa: install the `libosmesa6` system package and run with `MUJOCO_GL=osmesa` (the DLC
ships it via `reactor.yaml` `build.system_packages`). On first import LIBERO writes
`~/.libero/config.yaml`; `libero_eval.py` answers its interactive dataset-path prompt
non-interactively so this works under CI / non-interactive shells.

`--mode reference` runs on CPU anywhere; `--mode neuron` needs a Neuron host (the Neuron SDK
is imported only in that mode).

## Caveat

praxis-sim ships no real-cell `rig_profile`, so scene textures/lighting are synthetic while camera
geometry is ZED-X-calibrated → the sim is **visually OOD** for molmo. Low sim success is expected
OOD behavior and is kept separate from port fidelity (which is measured by GATE 5).
