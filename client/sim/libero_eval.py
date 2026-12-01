"""STAGE A2b: MolmoAct2-LIBERO closed-loop on LIBERO sim, on-device (Neuron).

Runs the allenai/MolmoAct2-LIBERO (Franka single-arm) checkpoint through our Trainium
engine inside the LIBERO simulator. Conventions mirror the validated OpenVLA/fastwam LIBERO
plumbing: agentview+wrist rotated 180 deg, 8-D proprio = eef_pos(3) + quat2axisangle(eef_quat)(3)
+ gripper_qpos(2), 7-D delta-EEF action executed through the task's OSC_POSE controller,
replan after n_action_steps. Reports per-task success on a fixed slice.

NOTE: this is a careful reimplementation mirroring the documented contract + fastwam's
validated LIBERO env plumbing; it is NOT the upstream LeRobot MolmoAct2 evaluator. Treat the
number as "the Trainium port drives LIBERO closed-loop and solves X on this slice", with the
usual small-N caveat vs the paper's full 500-episode-per-suite protocol.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

# torch AND torchvision must be imported BEFORE mujoco/robosuite. Importing the Triton-backed
# torch stack AFTER mujoco/robosuite has loaded its GL libraries segfaults the process (a
# native load-order conflict surfacing in triton / torchvision.ops). torchvision is otherwise
# pulled in only later, by the molmoact engine, so import it up here too. torch_neuronx is
# imported eagerly WHEN AVAILABLE (same ordering rule on a Neuron host) but guarded so the CPU
# `--mode reference` path runs on any machine with no Neuron SDK; in `--mode neuron` without the
# SDK the engine's own `_wire_neuron` import raises a clear error later.
import torch  # noqa: F401
import torchvision  # noqa: F401  MUST precede mujoco/robosuite (see note above)

try:
    import torch_neuronx  # noqa: F401
except ImportError:
    torch_neuronx = None

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "molmoact"))  # the runtime package (molmoact_rt / molmoact_hf)
sys.path.insert(0, os.path.join(ROOT, ".gate_libero_src"))

# LIBERO's get_task_init_states uses torch.load; torch>=2.6 defaults weights_only=True,
# which rejects the repo's .pruned_init pickles. These ship inside the LIBERO repo (trusted).
import functools  # noqa: E402

_orig_torch_load = torch.load
torch.load = functools.partial(_orig_torch_load, weights_only=False)  # noqa: F811

import pathlib  # noqa: E402

# On first import LIBERO interactively prompts for a dataset path (`input(...)`), which crashes
# with EOFError under any non-interactive/CI run. Answer "N" (keep the default dataset path) so
# LIBERO writes ~/.libero/config.yaml non-interactively on first use; a no-op once it exists.
import builtins  # noqa: E402

_real_input = builtins.input
builtins.input = lambda *a, **k: "N"
try:
    from libero.libero import benchmark, get_libero_path  # noqa: E402
    from libero.libero.envs import OffScreenRenderEnv  # noqa: E402
finally:
    builtins.input = _real_input

CKPT = os.path.join(ROOT, ".gate_libero_ckpt")
RES = 256
DUMMY = [0, 0, 0, 0, 0, 0, -1.0]


def quat2axisangle(quat):
    q = np.asarray(quat, np.float64).copy()
    q[3] = min(1.0, max(-1.0, q[3]))
    den = math.sqrt(1.0 - q[3] * q[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (q[:3] * 2.0 * math.acos(q[3])) / den


def proprio_from_obs(obs):
    return np.concatenate([
        np.asarray(obs["robot0_eef_pos"], np.float32),
        quat2axisangle(obs["robot0_eef_quat"]).astype(np.float32),
        np.asarray(obs["robot0_gripper_qpos"], np.float32),
    ]).astype(np.float32)


def views_from_obs(obs):
    # 180-deg rotation to match LIBERO train preprocessing (OpenVLA/fastwam convention)
    agent = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    return agent, wrist


def run_task(engine, task, task_id, suite, n_inits, max_steps, settle, n_act,
             out_dir, video=True):
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=RES, camera_widths=RES)
    env.seed(42)
    init_states = suite.get_task_init_states(task_id)
    recs = []
    for j in range(min(n_inits, len(init_states))):
        env.reset()
        env.set_init_state(init_states[j])
        obs = None
        for _ in range(settle):
            obs, _, _, _ = env.step(DUMMY)
        frames = []
        success = False
        calls, call_ms = 0, []
        t = 0
        while t < max_steps:
            agent, wrist = views_from_obs(obs)
            state = proprio_from_obs(obs)
            t0 = time.monotonic()
            chunk = np.asarray(
                engine.predict([agent, wrist], state, task.language, seed=0), np.float32)
            call_ms.append((time.monotonic() - t0) * 1e3)
            calls += 1
            for a in chunk[:n_act]:
                obs, r, done, info = env.step([float(x) for x in a])
                t += 1
                if video and t % 2 == 0:
                    frames.append(np.concatenate(views_from_obs(obs), axis=1))
                if done:
                    success = True
                    break
            if success or t >= max_steps:
                break
        rec = {
            "suite": suite.name, "task_id": task_id, "task": task.language,
            "init": j, "success": bool(success), "steps": t, "calls": calls,
            "latency_ms_p50": round(float(np.percentile(call_ms, 50)), 1) if call_ms else None,
        }
        recs.append(rec)
        print(json.dumps(rec), flush=True)
        if video and frames:
            try:
                import imageio.v2 as imageio
                stem = f"{suite.name}_t{task_id}_i{j}_{'ok' if success else 'fail'}"
                with imageio.get_writer(os.path.join(out_dir, stem + ".mp4"), fps=20) as w:
                    for f in frames:
                        w.append_data(f)
            except Exception as e:  # noqa: BLE001
                print(f"  (mp4 skip: {e})", flush=True)
    env.close()
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--tasks", default="0,1,2")
    ap.add_argument("--inits", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--settle", type=int, default=10)
    ap.add_argument("--n-action-steps", type=int, default=10)
    ap.add_argument("--mode", default="neuron", choices=["neuron", "reference"])
    ap.add_argument("--out", default=os.path.join(ROOT, ".gate_a2_out"))
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from molmoact_rt.engine import MolmoAct2Engine
    eng = MolmoAct2Engine(CKPT, mode=args.mode, norm_tag="libero",
                          action_shape=(10, 7), state_dim=8, num_cameras=2)
    t0 = time.time()
    eng.load()
    print(f"[{args.mode}] engine loaded+warmed in {time.time()-t0:.0f}s", flush=True)

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task_ids = [int(x) for x in args.tasks.split(",")]
    allrecs = []
    for tid in task_ids:
        task = suite.get_task(tid)
        print(f"\n=== {args.suite} task {tid}: {task.language} ===", flush=True)
        allrecs += run_task(eng, task, tid, suite, args.inits, args.max_steps,
                            args.settle, args.n_action_steps, args.out, video=not args.no_video)
    with open(os.path.join(args.out, f"{args.suite}_summary.json"), "w") as fh:
        json.dump(allrecs, fh, indent=1)
    n = len(allrecs)
    s = sum(r["success"] for r in allrecs)
    print(f"\n==== STAGE A2b LIBERO ({args.suite}, {args.mode}) ====", flush=True)
    for r in allrecs:
        print(f"  t{r['task_id']} init{r['init']} success={r['success']} "
              f"steps={r['steps']}", flush=True)
    print(f"SUCCESS {s}/{n} = {100.0*s/max(n,1):.1f}%  (slice; mode={args.mode})", flush=True)


if __name__ == "__main__":
    main()
