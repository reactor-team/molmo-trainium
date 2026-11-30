"""MolmoYamPolicy: drive the bimanual-YAM sim with the GPU molmoact2 prod path.

Mirrors praxis.sim.yam_loop.YamModelPolicy (YamPolicy protocol: name/reset/act), but
calls molmo's device-free model entry (the exact computation the serving app's model
half runs: MolmoAct2BimanualYAMPolicy.predict(3 cams, 14-state, task) -> [30,14]) and
returns absolute joint targets instead of ee-pose.

Convention alignment (GATE 1):
  * cameras: sim top/wrist_left/wrist_right -> molmo top/left/right.
  * state:   14-D joints read from qpos in checkpoint order (YamJointEnv.joint_state).
  * joints:  direct order joint1..6 -> joint_0..5 (ranges match the I2RT-YAM envelope).
  * gripper: sim grip 0=open/1=closed, [0,1]  ==  molmo gripper.pos convention.
  * prompt:  the task caption (ABC-130k training text).
  * executed_step: monotonic replan counter (incremented per replan call), the app's
    replan gate; molmo is called once per replan.
"""
from __future__ import annotations

import numpy as np


class MolmoYamPolicy:
    name = "molmo"

    def __init__(self, policy, prompt: str | None = None, exec_horizon: int = 24):
        # `policy` is a loaded MolmoAct2BimanualYAMPolicy (the GPU policy path) or any object
        # exposing .predict(images:list[np.ndarray], state:np.ndarray, task:str)->[30,14].
        self.policy = policy
        self.prompt = prompt
        self.exec_horizon = int(exec_horizon)
        self.env = None
        self._task_prompt = ""
        self.executed_step = 0
        self.calls = 0
        self.last_chunk = None
        self.log = []  # per-call record for port parity (GATE 5)

    def reset(self, env, seed: int) -> None:
        self.env = env
        self._task_prompt = env.prompt if self.prompt is None else self.prompt
        self.executed_step = 0
        self.calls = 0
        self.last_chunk = None
        self.log = []

    def _views(self, obs):
        v = obs.views
        # sim -> molmo camera identity
        return [np.asarray(v["top"]), np.asarray(v["wrist_left"]), np.asarray(v["wrist_right"])]

    def act(self, obs) -> np.ndarray:
        """Return a [30,14] absolute-joint action chunk for the current observation."""
        images = self._views(obs)
        state = self.env.joint_state()  # 14-D, checkpoint order
        chunk = np.asarray(
            self.policy.predict(images, state, self._task_prompt), dtype=np.float32
        )
        assert chunk.shape == (30, 14), f"expected [30,14], got {chunk.shape}"
        self.calls += 1
        self.executed_step += 1
        self.last_chunk = chunk
        self.log.append({
            "call": self.calls,
            "executed_step": self.executed_step,
            "state": state.tolist(),
            "task": self._task_prompt,
            "chunk": chunk.tolist(),
            "view_shapes": [list(im.shape) for im in images],
        })
        return chunk

    @staticmethod
    def split_row(row: np.ndarray):
        """[14] -> (qpos_targets (2,6), grips (2,))."""
        row = np.asarray(row, dtype=np.float64)
        left_q, left_g = row[0:6], row[6]
        right_q, right_g = row[7:13], row[13]
        return np.stack([left_q, right_q]), np.array([left_g, right_g])
