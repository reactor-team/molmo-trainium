"""STAGE A1 — closed-loop on Trainium with the Neuron engine IN the loop.

The Neuron engine (molmoact_rt.engine, mode="neuron") drives the bimanual-YAM MuJoCo sim
closed-loop: render frame -> Neuron [30,14] -> step_joints -> physics advances -> next
frame depends on Neuron's own action -> repeat. This is NOT frozen-frame replay parity;
every observation is produced by the physics the model itself just drove.

No NVIDIA GPU on the Trainium box, so MuJoCo renders on CPU (osmesa). Model inference is
on a real NeuronCore. Reports per-task success/progress, mp4 per episode, and in-loop
per-call Neuron latency p50/p90.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

# IMPORTANT: torch_neuronx MUST be imported before mujoco/osmesa. Importing mujoco (osmesa
# llvmpipe) first and then torch_neuronx segfaults in this DLC; the reverse order is clean.
import numpy as np
import torch  # noqa: E402,F401
import torch_neuronx  # noqa: E402,F401

THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS)
# The runtime package lives in <repo>/molmoact (client/sim is two levels down).
sys.path.insert(0, os.path.abspath(os.path.join(THIS, "..", "..", "molmoact")))

import praxis_sim  # noqa: E402,F401  (GL before mujoco)
from drive_molmo_yam import CONTROL_HZ, compose, write_mp4  # noqa: E402
from molmo_policy import MolmoYamPolicy  # noqa: E402
from praxis_sim.yam_env import YamEnvConfig  # noqa: E402
from praxis_sim.yam_scene import YamSceneConfig  # noqa: E402
from praxis_sim.yam_tasks import YamTaskConfig  # noqa: E402
from yam_joint_env import YamJointEnv  # noqa: E402


def pct(xs, p):
    return float(np.percentile(np.asarray(xs, float), p)) if xs else float("nan")


def run(engine, env, seed, exec_horizon, out_dir, task, video=True):
    obs = env.reset(seed)
    limit = env.max_ticks
    linger = round(1.0 * CONTROL_HZ)
    lims = env.joint_limits()
    lo, hi = lims[:, :, 0], lims[:, :, 1]
    frames = [compose(obs.views, [f"{task} seed {seed}", "reset (neuron)"])] if video else []
    call_ms, calls = [], 0
    success_at = None
    done = False
    prompt = env.prompt
    wall0 = time.monotonic()
    while not done and env.tick_count < limit:
        state = env.joint_state()
        images = [np.asarray(obs.views[k]) for k in ("top", "wrist_left", "wrist_right")]
        t0 = time.monotonic()
        chunk = np.asarray(engine.predict(images, state, prompt, seed=0), np.float32)
        call_ms.append((time.monotonic() - t0) * 1e3)
        calls += 1
        assert chunk.shape == (30, 14), chunk.shape
        for row in chunk[:exec_horizon]:
            qpos, grips = MolmoYamPolicy.split_row(row)
            obs = env.step_joints(np.clip(qpos, lo, hi), grips)
            st = env.task.status
            if video:
                frames.append(compose(obs.views, [
                    f"t {env.tick_count/CONTROL_HZ:4.1f}s call {calls} "
                    f"{'SUCCESS' if st.success else ''}",
                    f"progress {st.metrics.get('progress', 0.0):.2f}",
                    prompt[:60]]))
            if st.success and success_at is None:
                success_at = env.tick_count
            if env.tick_count >= limit or (success_at is not None
                                           and env.tick_count - success_at >= linger):
                done = True
                break
    summ = env.summary()
    rec = {
        "task": task, "seed": int(seed), "backend": "neuron",
        "success": bool(summ.get("success")),
        "progress": round(float(summ.get("progress") or 0.0), 3),
        "ticks": int(env.tick_count), "max_ticks": int(limit),
        "calls": calls,
        "latency_ms_p50": round(pct(call_ms, 50), 1),
        "latency_ms_p90": round(pct(call_ms, 90), 1),
        "latency_ms_mean": round(float(np.mean(call_ms)) if call_ms else 0.0, 1),
        "ik_misses": summ.get("ik_misses"),
        "wall_s": round(time.monotonic() - wall0, 1),
        "prompt": prompt,
    }
    stem = os.path.join(out_dir, f"{task}_s{seed:03d}_neuron")
    if video and frames:
        write_mp4(stem + ".mp4", frames)
    with open(stem + ".json", "w") as fh:
        json.dump({**rec, "call_ms": [round(x, 1) for x in call_ms]}, fh, indent=1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="screwdriver_in_bin,cup_by_coaster,block_tower")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--exec-horizon", type=int, default=24)
    ap.add_argument("--weights", default="/weights")
    ap.add_argument("--out", default="./gate_a1_out")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from molmoact_rt.engine import MolmoAct2Engine
    eng = MolmoAct2Engine(args.weights, mode="neuron")
    t0 = time.time()
    eng.load()
    print(f"neuron engine loaded+warmed in {time.time()-t0:.0f}s", flush=True)

    scene = YamSceneConfig()
    results, all_ms = [], []
    for task in args.tasks.split(","):
        env = YamJointEnv(YamEnvConfig(scene=scene, task=YamTaskConfig(name=task), render=True))
        for seed in range(args.seeds):
            print(f"\n=== {task} seed {seed} (neuron-in-loop) ===", flush=True)
            rec = run(eng, env, seed, args.exec_horizon, args.out, task, video=not args.no_video)
            results.append(rec)
            with open(os.path.join(
                    args.out, f"{task}_s{seed:03d}_neuron.json")) as fh:
                all_ms += json.load(fh)["call_ms"]
            print(json.dumps({k: rec[k] for k in (
                "task", "seed", "success", "progress", "ticks", "calls",
                "latency_ms_p50", "latency_ms_p90")}), flush=True)
        env.close()
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print("\n==== STAGE A1 SUMMARY (Neuron in the loop, Trainium) ====", flush=True)
    for r in results:
        print(f"{r['task']:20s} s{r['seed']} success={r['success']} progress={r['progress']:.2f} "
              f"ticks={r['ticks']}/{r['max_ticks']} calls={r['calls']} "
              f"p50={r['latency_ms_p50']}ms p90={r['latency_ms_p90']}ms", flush=True)
    print(f"\nin-loop Neuron latency overall: p50={pct(all_ms,50):.1f}ms "
          f"p90={pct(all_ms,90):.1f}ms (n={len(all_ms)} calls)", flush=True)


if __name__ == "__main__":
    main()
