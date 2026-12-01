# /// script
# requires-python = ">=3.12"
# dependencies = ["reactor-sdk==1.15.0", "numpy>=2.1", "pillow>=11"]
# ///
"""Send three camera views and the robot state to MolmoAct2 and print the action chunks."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from reactor_sdk import Reactor, time_micros

CAMERAS = ("top", "left", "right")
DEFAULT_IMAGES = Path(__file__).resolve().parents[1] / "molmoact" / "weights" / "assets"
# The sample observation from the checkpoint's model card, matching its three sample images.
SAMPLE_TASK = "Place cups and plate in dishwasher rack, dispose of food waste, and organize remaining items."
SAMPLE_STATE = [
    -0.06656748056411743,
    0.014686808921396732,
    0.016594186425209045,
    -0.08602273464202881,
    -0.014686808921396732,
    0.13904783129692078,
    0.9922363758087158,
    0.19512474536895752,
    0.010872052982449532,
    0.010872052982449532,
    -0.06771191209554672,
    -0.07305257022380829,
    -0.08945601433515549,
    0.9888537526130676,
]


def load_views(directory: Path) -> dict[str, np.ndarray]:
    """Read sample_<camera>_rgb.png for each camera, as shipped with the checkpoint."""
    views = {}
    for camera in CAMERAS:
        path = directory / f"sample_{camera}_rgb.png"
        views[camera] = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return views


def payload(message: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    """Return a model message's type and fields, with or without a data envelope."""
    data = message.get("data", message)
    return message.get("type"), data if isinstance(data, dict) else {}


async def publish_cameras(
    session: Reactor, views: dict[str, np.ndarray], fps: float
) -> None:
    """Push the three views continuously, with one capture time per observation."""
    while True:
        captured = time_micros()
        for camera, frame in views.items():
            session.track(camera).push_frame(frame, capture_time_us=captured)
        await asyncio.sleep(1.0 / fps)


async def run(args: argparse.Namespace) -> None:
    views = load_views(args.images)
    async with Reactor(
        args.model,
        api_key=os.environ.get("REACTOR_API_KEY"),
        local=args.local,
        **({"api_url": args.url} if args.url else {}),
    ) as session:
        loop = asyncio.get_running_loop()
        received: asyncio.Queue = asyncio.Queue()

        def on_message(message: dict[str, Any]) -> None:
            kind, data = payload(message)
            if kind in ("action_prediction", "prediction_failed"):
                loop.call_soon_threadsafe(received.put_nowait, (kind, data))

        session.on("message", on_message)
        await session.connect()
        for camera in CAMERAS:
            await session.track(camera).publish()

        await session.send_command(
            "set_task_description", {"task_description": args.task}
        )
        state = {"state": args.state, "capture_us": time_micros(), "seq": 0}
        await session.send_command("set_state_json", {"state_json": json.dumps(state)})

        publisher = asyncio.create_task(publish_cameras(session, views, args.fps))
        try:
            for step in range(args.chunks):
                sent = time.perf_counter()
                await session.send_command(
                    "set_executed_step_json",
                    {"executed_step_json": json.dumps({"step": step})},
                )
                while True:
                    kind, data = await asyncio.wait_for(
                        received.get(), timeout=args.timeout
                    )
                    if kind == "prediction_failed":
                        print(
                            f"step {step}: failed ({data.get('code')}): {data.get('reason')}"
                        )
                        continue
                    if data.get("request_step") == step:
                        break
                action = np.asarray(data["action"], dtype=np.float32)
                elapsed = (time.perf_counter() - sent) * 1000
                print(f"step {step}: action {action.shape} in {elapsed:.0f} ms")
                print(f"  first row: {np.array2string(action[0], precision=3)}")
        finally:
            publisher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await publisher


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="molmo-trainium")
    parser.add_argument(
        "--local", action="store_true", help="connect to a runtime on this machine"
    )
    parser.add_argument("--url", help="runtime or API URL, when not the default")
    parser.add_argument(
        "--images",
        type=Path,
        default=DEFAULT_IMAGES,
        help="directory with sample_top_rgb.png, sample_left_rgb.png and sample_right_rgb.png",
    )
    parser.add_argument("--task", default=SAMPLE_TASK)
    parser.add_argument(
        "--state",
        type=float,
        nargs=14,
        default=SAMPLE_STATE,
        help="left joints 0-5 (rad), left gripper (0-1), right joints 0-5, right gripper",
    )
    parser.add_argument("--chunks", type=int, default=3)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument(
        "--timeout", type=float, default=120.0, help="seconds to wait per chunk"
    )
    args = parser.parse_args()
    if args.chunks < 1 or not 0 < args.fps <= 60:
        parser.error("chunks must be positive and fps in (0, 60]")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
