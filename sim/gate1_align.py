"""GATE 1 (model-free): pull sim joint order/limits/HOME + camera layout and compare
against molmo's yam_dual_molmoact2 norm_stats. Emits an explicit convention verdict."""
import json
import os
import sys

import numpy as np

THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS)

import praxis_sim  # noqa  (MUJOCO_GL before mujoco)
from praxis_sim import yam_scene as ys
from praxis_sim.yam_env import YamEnvConfig
from praxis_sim.yam_scene import YamSceneConfig
from praxis_sim.yam_tasks import YamTaskConfig
from yam_joint_env import YamJointEnv

NS = os.environ.get("MOLMO_NORM_STATS", "./weights/norm_stats.json")

env = YamJointEnv(YamEnvConfig(scene=YamSceneConfig(),
                               task=YamTaskConfig(name="screwdriver_in_bin"),
                               render=False))
env.reset(0)
m, d = env.model, env.data

print("=== SIM joints (per arm, order joint1..6) ===")
lims = env.joint_limits()  # (2,6,2)
home = {s: tuple(ys.HOME[s]) for s in ys.SIDES}
for k, side in enumerate(ys.SIDES):
    print(f"[{side}] HOME={tuple(round(x,3) for x in home[side])}")
    for j in range(6):
        print(f"   j{j}: range=[{lims[k,j,0]:+.3f},{lims[k,j,1]:+.3f}]  HOME={home[side][j]:+.3f}")

print("\n=== SIM gripper ===")
print(f"FINGER_OPEN={ys.FINGER_OPEN}  GRIP_OBS_MAX={ys.GRIP_OBS_MAX}  obs: 0=open,1=closed")

print("\n=== SIM full 14-state at HOME (checkpoint order) ===")
st = env.joint_state()
print(np.round(st, 3).tolist())

print("\n=== SIM cameras (MODEL_VIEWS top/wrist_left/wrist_right) ===")
sc = YamSceneConfig()
print(f"image render size = {sc.image_width}x{sc.image_height}" if hasattr(sc, "image_width")
      else f"scene cfg: {sc}")
import mujoco
for name in ys.MODEL_VIEWS:
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, name)
    if cid < 0:
        print(f"  {name}: NOT FOUND")
        continue
    pos = m.cam_pos[cid]
    fovy = m.cam_fovy[cid]
    print(f"  {name}: pos={np.round(pos,4).tolist()} fovy={float(fovy):.2f}")

print("\n=== MOLMO yam_dual_molmoact2 norm_stats ===")
ns = json.load(open(NS))
block = ns["metadata_by_tag"]["yam_dual_molmoact2"]
print("camera_keys :", block["camera_keys"])
print("control_mode:", block["control_mode"], "| normalize_gripper:", block["normalize_gripper"],
      "| action_horizon:", block["action_horizon"])
ss = block["state_stats"]
az = block["action_stats"]
print("state names :", ss["names"])


def arr(stats, name):
    v = stats.get(name)
    return np.asarray(v, np.float64) if v is not None else None


names = ["L_j0", "L_j1", "L_j2", "L_j3", "L_j4", "L_j5", "L_grip",
         "R_j0", "R_j1", "R_j2", "R_j3", "R_j4", "R_j5", "R_grip"]
smean, smin, smax = arr(ss, "mean"), arr(ss, "min"), arr(ss, "max")
sq01, sq99 = arr(ss, "q01"), arr(ss, "q99")
print("state_stats keys:", list(ss.keys()))
print(f"{'idx':>10} {'sim_range':>18} {'simHOME':>9} | {'molmo_min':>9} {'molmo_max':>9} "
      f"{'molmo_mean':>10} {'m_q01':>8} {'m_q99':>8}")
simflat_lo = np.concatenate([lims[0, :, 0], [0], lims[1, :, 0], [0]])
simflat_hi = np.concatenate([lims[0, :, 1], [1], lims[1, :, 1], [1]])
simhome = st
for i, nm in enumerate(names):
    q01 = sq01[i] if sq01 is not None else float("nan")
    q99 = sq99[i] if sq99 is not None else float("nan")
    print(f"{nm:>10} [{simflat_lo[i]:+.2f},{simflat_hi[i]:+.2f}] {simhome[i]:+9.3f} | "
          f"{smin[i]:+9.3f} {smax[i]:+9.3f} {smean[i]:+10.3f} {q01:+8.3f} {q99:+8.3f}")

print("\n=== VERDICT checks ===")
# gripper indices
print("gripper idx 6,13 molmo min/max:",
      [round(smin[6],3), round(smax[6],3)], [round(smin[13],3), round(smax[13],3)])
# joint envelope containment: does molmo [min,max] fit inside sim joint range (same embodiment)?
for i, nm in enumerate(names):
    if i in (6, 13):
        continue
    inside = (smin[i] >= simflat_lo[i] - 0.15) and (smax[i] <= simflat_hi[i] + 0.15)
    sign_home = "SAME" if np.sign(simhome[i]) == np.sign(smean[i]) or abs(simhome[i]) < 0.1 or abs(smean[i]) < 0.1 else "OPP"
    print(f"  {nm}: molmo-range-inside-sim={inside}  home_vs_mean_sign={sign_home}")
env.close()
