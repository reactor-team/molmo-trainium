# /// script
# requires-python = ">=3.12"
# dependencies = ["reactor-sdk==1.15.0", "numpy>=2.1", "pillow>=11"]
# ///
"""Ask a deployed MolmoAct2-BimanualYAM model for action chunks and print them.

The script connects to the model on Reactor with the Python SDK, streams one observation
(three camera images, the robot state and a task instruction) and requests a few action
chunks. By default it sends the sample observation published with the checkpoint, so it
runs as soon as the weights are downloaded and the model is deployed:

    export REACTOR_PROJECT=<your-org>/molmo-trainium
    export REACTOR_API_KEY=<your API key>
    uv run client/policy_client.py

It prints the actions and never moves a robot. A real robot client sends its own camera
frames and measured state, and executes each chunk before asking for the next one.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from reactor_sdk import Reactor, time_micros

#: Camera track names, in the order the model was trained on.
CAMERAS = ("top", "left", "right")

#: `hf download allenai/MolmoAct2-BimanualYAM --local-dir weights` puts the sample images here.
DEFAULT_IMAGES = Path(__file__).resolve().parents[1] / "molmoact" / "weights" / "assets"

#: The task and robot state from the checkpoint's model card, matching its sample images.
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
    """Read sample_<camera>_rgb.png for each camera as an RGB uint8 array."""
    views = {}
    for camera in CAMERAS:
        path = directory / f"sample_{camera}_rgb.png"
        if not path.is_file():
            sys.exit(
                f"{path} not found. Download the weights first (from molmoact/):\n"
                "  hf download allenai/MolmoAct2-BimanualYAM --local-dir weights\n"
                "or pass --images with a directory holding your own three images."
            )
        views[camera] = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return views


def message_fields(message: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    """Return a model message's type and its fields, whether or not they sit under "data"."""
    data = message.get("data", message)
    return message.get("type"), data if isinstance(data, dict) else {}


async def stream_cameras(
    session: Reactor, views: dict[str, np.ndarray], fps: float
) -> None:
    """Send the three views over and over, as a live camera would.

    The model predicts only from frames that arrived after its previous chunk, and it
    matches the three views by capture time, so all three frames of one observation share
    the same timestamp.
    """
    while True:
        captured = time_micros()
        for camera, frame in views.items():
            session.track(camera).push_frame(frame, capture_time_us=captured)
        await asyncio.sleep(1.0 / fps)


async def next_chunk(received: asyncio.Queue, step: int, timeout: float) -> np.ndarray:
    """Wait for the action chunk the model computed for `step`."""
    while True:
        try:
            kind, data = await asyncio.wait_for(received.get(), timeout=timeout)
        except TimeoutError:
            sys.exit(
                f"No action chunk after {timeout:.0f} s. Check that the model is running "
                "(reactor status production) and that --model names its project."
            )
        if kind == "prediction_failed":
            # The model could not compute this chunk and will try again shortly.
            print(f"step {step}: failed ({data.get('code')}): {data.get('reason')}")
            continue
        if data.get("request_step") == step:
            return np.asarray(data["action"], dtype=np.float32)


async def run(args: argparse.Namespace) -> None:
    views = load_views(args.images)
    async with Reactor(
        args.model,
        api_key=os.environ["REACTOR_API_KEY"],
        **({"api_url": args.url} if args.url else {}),
    ) as session:
        # SDK callbacks may run on another thread; hand each message to the loop through a queue.
        loop = asyncio.get_running_loop()
        received: asyncio.Queue = asyncio.Queue()

        def on_message(message: dict[str, Any]) -> None:
            kind, data = message_fields(message)
            if kind in ("action_prediction", "prediction_failed"):
                loop.call_soon_threadsafe(received.put_nowait, (kind, data))

        session.on("message", on_message)
        await session.connect()
        for camera in CAMERAS:
            await session.track(camera).publish()

        # The task and the robot state are session state: set them once, and again
        # whenever they change.
        await session.send_command(
            "set_task_description", {"task_description": args.task}
        )
        state = {"state": args.state, "capture_us": time_micros(), "seq": 0}
        await session.send_command("set_state_json", {"state_json": json.dumps(state)})

        cameras = asyncio.create_task(stream_cameras(session, views, args.fps))
        try:
            for step in range(args.chunks):
                # Raising executed_step asks for one new chunk. A robot raises it after
                # it has executed the previous chunk.
                started = time.perf_counter()
                await session.send_command(
                    "set_executed_step_json",
                    {"executed_step_json": json.dumps({"step": step})},
                )
                action = await next_chunk(received, step, args.timeout)
                elapsed_ms = (time.perf_counter() - started) * 1000
                # 30 rows of 14 targets: left arm joints 0-5 (rad), left gripper (0-1),
                # right arm joints 0-5, right gripper.
                print(f"step {step}: action {action.shape} in {elapsed_ms:.0f} ms")
                print(f"  first row: {np.array2string(action[0], precision=3)}")
        finally:
            cameras.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await cameras


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model",
        default=os.environ.get("REACTOR_PROJECT"),
        help="the deployed project, <org>/<name> (default: REACTOR_PROJECT)",
    )
    parser.add_argument("--url", help="Reactor API URL, if not the default")
    parser.add_argument(
        "--images",
        type=Path,
        default=DEFAULT_IMAGES,
        help="directory with sample_top_rgb.png, sample_left_rgb.png and sample_right_rgb.png",
    )
    parser.add_argument("--task", default=SAMPLE_TASK, help="task instruction")
    parser.add_argument(
        "--state",
        type=float,
        nargs=14,
        default=SAMPLE_STATE,
        help="left joints 0-5 (rad), left gripper (0 closed, 1 open), right joints 0-5, right gripper",
    )
    parser.add_argument(
        "--chunks", type=int, default=3, help="action chunks to request"
    )
    parser.add_argument(
        "--fps", type=float, default=10.0, help="camera frames per second"
    )
    parser.add_argument(
        "--timeout", type=float, default=120.0, help="seconds to wait for each chunk"
    )
    args = parser.parse_args()
    if args.chunks < 1 or not 0 < args.fps <= 60:
        parser.error("--chunks must be at least 1 and --fps in (0, 60]")
    if not args.model:
        parser.error("set REACTOR_PROJECT=<your-org>/molmo-trainium or pass --model")
    if not os.environ.get("REACTOR_API_KEY"):
        sys.exit("Set REACTOR_API_KEY: https://www.reactor.inc/account/api-keys")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
