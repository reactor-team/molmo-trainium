"""YamEnv extension with a direct joint-control path (bypasses DLS-IK).

molmoact2 is a joint-space policy (14-D absolute joint targets, checkpoint order
left_joint_0..5,left_gripper,right_joint_0..5,right_gripper). The stock YamEnv.step
takes ee-pose + runs IK. `step_joints` sets the 6 joint-position actuators of each arm
directly and reuses the same substep ramp/feed-forward, so the MuJoCo physics is
identical to the stock env minus the IK layer. `joint_state` reads the 14-D molmo
state back out of qpos.
"""
from __future__ import annotations

import math

import numpy as np

import praxis_sim  # noqa: F401  (sets MUJOCO_GL before mujoco import)
from praxis_sim.yam_env import YamEnv, YamObservation
from praxis_sim.yam_scene import SIDES


class YamJointEnv(YamEnv):
    """YamEnv that can be driven by absolute joint targets."""

    def joint_limits(self) -> np.ndarray:
        """Return (2,6,2) [min,max] joint ranges for [left,right] arms, from the model."""
        qadr = self.model.jnt_qposadr.tolist()
        lims = np.zeros((2, 6, 2), np.float64)
        for k, side in enumerate(SIDES):
            arm = self.arms[side]
            for j in range(6):
                jid = qadr.index(int(arm.qpos_adr[j]))
                lo, hi = self.model.jnt_range[jid]
                if not bool(self.model.jnt_limited[jid]) or hi <= lo:
                    lo, hi = -6.2832, 6.2832  # unlimited joint: +-2pi
                lims[k, j] = (lo, hi)
        return lims

    def joint_state(self) -> np.ndarray:
        """Return the 14-D molmo state from qpos: [L j0..5, L grip, R j0..5, R grip]."""
        out = []
        for side in SIDES:
            arm = self.arms[side]
            out.extend(self.data.qpos[arm.qpos_adr].tolist())
            out.append(arm.grip())  # observed grip, 0=open .. ~0.95=closed
        return np.asarray(out, dtype=np.float32)

    def step_joints(self, qpos_targets: np.ndarray, grips: np.ndarray) -> YamObservation:
        """Execute one row of absolute joint targets (2,6) + grips (2,), one 15 Hz tick.

        Mirrors YamEnv.step but skips arm.plan/DLS-IK: the commanded joints ARE the
        actuator targets. Uses the same _run_substeps ramp + feed-forward.
        """
        qpos_targets = np.asarray(qpos_targets, dtype=np.float64).reshape(2, 6)
        grips = np.asarray(grips, dtype=np.float64).reshape(2)
        prev: dict[str, np.ndarray] = {}
        new: dict[str, np.ndarray] = {}
        for k, side in enumerate(SIDES):
            arm = self.arms[side]
            prev[side] = arm.q_cmd.copy()
            q = qpos_targets[k]
            if not np.all(np.isfinite(q)):
                q = arm.q_cmd.copy()  # hold on a bad row
            new[side] = q
            g = float(grips[k])
            if math.isfinite(g):
                arm.grip_cmd = float(np.clip(g, 0.0, 1.0))
        self._run_substeps(prev, new)
        for side in SIDES:
            self.arms[side].q_cmd = new[side]
        self.tick_count += 1
        self.task.update(self.data, self.table_xy)
        return self.observe()
