"""GATE 2/3/4 driver: molmoact2 driving the bimanual-YAM MuJoCo sim closed-loop.

Faithful port of praxis.sim.yam_loop.run_yam_episode, but joint-controlled
(YamJointEnv.step_joints, bypassing IK) and driven by MolmoYamPolicy (the GPU MolmoAct2
policy's predict). Records per-call (3 views + 14-state + task + chunk) to an npz for the
GATE-5 port-parity replay, and writes an mp4 per episode.

Control-rate mapping: 1 action row = 1 sim tick (15 Hz); replan every `exec_horizon`
rows (default 24, the praxis bimanual serve default) with a fresh observation; the
remaining rows of the 30-row chunk are dropped at replan.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS)

import praxis_sim  # noqa: F401,E402  (MUJOCO_GL before mujoco)
from praxis_sim.yam_env import YamEnvConfig  # noqa: E402
from praxis_sim.yam_scene import YamSceneConfig  # noqa: E402
from praxis_sim.yam_tasks import YAM_TASKS, YamTaskConfig  # noqa: E402

from yam_joint_env import YamJointEnv  # noqa: E402
from molmo_policy import MolmoYamPolicy  # noqa: E402

CONTROL_HZ = 15
MOLMO_CODE = os.environ.get("MOLMO_GPU_CODE", "")  # path to the GPU MolmoAct2 policy code (bring your own)
CKPT = os.environ.get("MOLMO_WEIGHTS", "./weights")


def load_molmo(device_id=0):
    sys.path.insert(0, MOLMO_CODE)
    from policy_impl import MolmoAct2BimanualYAMPolicy, knobs_from_config
    cfg = {"norm_tag": "yam_dual_molmoact2", "dtype": "float32", "num_steps": 10,
           "enable_cuda_graph": True, "normalize_language": True, "seed": 0}
    pol = MolmoAct2BimanualYAMPolicy(CKPT, device_id, knobs_from_config(cfg))
    t0 = time.time()
    pol.load()
    print(f"molmo loaded+warmed in {time.time()-t0:.0f}s", flush=True)
    return pol


def _text(img, lines):
    try:
        from PIL import Image, ImageDraw
        im = Image.fromarray(img)
        d = ImageDraw.Draw(im)
        for i, ln in enumerate(lines):
            d.text((4, 4 + 12 * i), ln, fill=(255, 255, 0))
        return np.asarray(im)
    except Exception:
        return img


def compose(views, lines):
    cols = []
    h = max(views[k].shape[0] for k in ("top", "wrist_left", "wrist_right"))
    for k in ("top", "wrist_left", "wrist_right"):
        im = np.asarray(views[k])
        if im.shape[0] != h:
            im = np.concatenate([im, np.zeros((h - im.shape[0], im.shape[1], 3), np.uint8)], 0)
        cols.append(im)
        cols.append(np.full((h, 3, 3), 50, np.uint8))
    frame = np.concatenate(cols[:-1], 1)
    return _text(frame, lines)


def write_mp4(path, frames):
    try:
        import imageio.v2 as imageio
        with imageio.get_writer(path, fps=CONTROL_HZ, codec="libx264", quality=6) as w:
            for f in frames:
                w.append_data(f)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  (mp4 skipped: {e})", flush=True)
        return False


def run_episode(env, policy, seed, exec_horizon, out_dir, task, *,
                stop_on_success=True, after_success_s=1.0, video=True, save_parity=True):
    obs = env.reset(seed)
    policy.reset(env, seed)
    limit = env.max_ticks
    linger = round(after_success_s * CONTROL_HZ)
    lims = env.joint_limits()  # (2,6,2)
    lo, hi = lims[:, :, 0], lims[:, :, 1]
    frames = []
    call_s = []
    success_at = None
    done = False
    wall0 = time.monotonic()
    if video:
        frames.append(compose(obs.views, [f"{task} seed {seed}", "reset"]))
    while not done and env.tick_count < limit:
        t0 = time.monotonic()
        chunk = policy.act(obs)  # [30,14]
        call_s.append(time.monotonic() - t0)
        for row in chunk[:exec_horizon]:
            qpos, grips = MolmoYamPolicy.split_row(row)
            qpos = np.clip(qpos, lo, hi)
            obs = env.step_joints(qpos, grips)
            st = env.task.status
            if video:
                frames.append(compose(obs.views, [
                    f"t {env.tick_count/CONTROL_HZ:4.1f}s call {policy.calls} "
                    f"{'SUCCESS' if st.success else ''}",
                    f"progress {st.metrics.get('progress', 0.0):.2f}",
                    env.prompt[:60]]))
            if st.success and success_at is None:
                success_at = env.tick_count
            if env.tick_count >= limit or (
                stop_on_success and success_at is not None
                and env.tick_count - success_at >= linger):
                done = True
                break
    summ = env.summary()
    rec = {
        "task": task, "seed": int(seed),
        "success": bool(summ.get("success")),
        "progress": round(float(summ.get("progress") or 0.0), 3),
        "ticks": int(env.tick_count), "max_ticks": int(limit),
        "calls": policy.calls,
        "mean_call_s": round(sum(call_s) / max(len(call_s), 1), 3),
        "ik_misses": summ.get("ik_misses"), "object_off_table": summ.get("object_off_table"),
        "wall_s": round(time.monotonic() - wall0, 1),
        "prompt": env.prompt,
    }
    stem = os.path.join(out_dir, f"{task}_s{seed:03d}")
    if video and frames:
        write_mp4(stem + ".mp4", frames)
    if save_parity and policy.log:
        log = policy.log
        obslog = policy._obs_log
        np.savez_compressed(
            stem + "_parity.npz",
            top=np.stack([o["_top"] for o in obslog]),
            left=np.stack([o["_left"] for o in obslog]),
            right=np.stack([o["_right"] for o in obslog]),
            state=np.stack([np.asarray(c["state"], np.float32) for c in log]),
            gpu_chunk=np.stack([np.asarray(c["chunk"], np.float32) for c in log]),
            task=np.array(rec["prompt"]),
        )
    json.dump({**rec, "call_log_states": [c["state"] for c in policy.log]},
              open(stem + ".json", "w"), indent=1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="screwdriver_in_bin,cup_by_coaster")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--exec-horizon", type=int, default=24)
    ap.add_argument("--out", default="./gate4_out")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--replay-smoke", action="store_true",
                    help="GATE 3: one task, run a few calls, assert chunk sanity, no rollout")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tasks = args.tasks.split(",")
    molmo = load_molmo(args.device_id)
    policy = MolmoYamPolicy(molmo, exec_horizon=args.exec_horizon)
    scene = YamSceneConfig()

    if args.replay_smoke:
        return replay_smoke(scene, policy, tasks[0])

    results = []
    envs = {}
    for task in tasks:
        for seed in range(args.seeds):
            if task not in envs:
                envs[task] = YamJointEnv(YamEnvConfig(
                    scene=scene, task=YamTaskConfig(name=task), render=True))
            env = envs[task]
            print(f"\n=== {task} seed {seed} ===", flush=True)
            rec = run_episode(env, _attach_obslog(policy), seed, args.exec_horizon,
                              args.out, task, video=not args.no_video)
            results.append(rec)
            print(json.dumps({k: rec[k] for k in
                              ("task", "seed", "success", "progress", "ticks", "calls",
                               "mean_call_s", "ik_misses")}), flush=True)
    for env in envs.values():
        env.close()
    json.dump(results, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print("\n==== GATE 4 SUMMARY ====", flush=True)
    for r in results:
        print(f"{r['task']:20s} s{r['seed']} success={r['success']} "
              f"progress={r['progress']:.2f} ticks={r['ticks']}/{r['max_ticks']} "
              f"calls={r['calls']} call_s={r['mean_call_s']}", flush=True)


def _attach_obslog(policy):
    # ensure the policy records raw views for parity (wrap act once)
    if getattr(policy, "_obs_patched", False):
        return policy
    policy._obs_log = []
    orig_act = policy.act

    def act2(obs):
        policy._obs_log.append({
            "_top": np.asarray(obs.views["top"]).copy(),
            "_left": np.asarray(obs.views["wrist_left"]).copy(),
            "_right": np.asarray(obs.views["wrist_right"]).copy(),
        })
        return orig_act(obs)
    policy.act = act2
    policy._obs_patched = True
    # reset clears _obs_log
    orig_reset = policy.reset

    def reset2(env, seed):
        policy._obs_log = []
        return orig_reset(env, seed)
    policy.reset = reset2
    return policy


def replay_smoke(scene, policy, task):
    print(f"\n==== GATE 3 replay smoke: {task} ====", flush=True)
    env = YamJointEnv(YamEnvConfig(scene=scene, task=YamTaskConfig(name=task), render=True))
    _attach_obslog(policy)
    obs = env.reset(0)
    policy.reset(env, 0)
    lims = env.joint_limits()
    lo, hi = lims[:, :, 0], lims[:, :, 1]
    ok = True
    for call in range(3):
        state = env.joint_state()
        chunk = policy.act(obs)
        finite = bool(np.isfinite(chunk).all())
        grips = chunk[:, [6, 13]]
        grip_ok = bool(((grips >= -0.05) & (grips <= 1.05)).all())
        qcols = [c for c in range(14) if c not in (6, 13)]
        q = chunk[:, qcols].reshape(30, 2, 6)
        in_lim = bool(((q >= lo - 0.2) & (q <= hi + 0.2)).all())
        # how far is the first commanded row from current state (should be modest)?
        step0 = float(np.max(np.abs(chunk[0] - state)))
        print(f" call {call}: finite={finite} grips_in_[0,1]={grip_ok} "
              f"joints_in_limits={in_lim} max|row0-state|={step0:.3f}", flush=True)
        print(f"   state[:7]  = {np.round(state[:7],3).tolist()}", flush=True)
        print(f"   chunk[0,:7]= {np.round(chunk[0,:7],3).tolist()}", flush=True)
        print(f"   chunk[-1,:7]={np.round(chunk[-1,:7],3).tolist()}", flush=True)
        ok = ok and finite and grip_ok and in_lim
        # advance a few ticks so call 1,2 see a slightly different scene
        for row in chunk[:8]:
            qp, gr = MolmoYamPolicy.split_row(row)
            obs = env.step_joints(np.clip(qp, lo, hi), gr)
    env.close()
    print(f"\nGATE 3 result: {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main() or 0)
