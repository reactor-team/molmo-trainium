"""Shared rendering helpers for the bimanual-YAM sim drivers.

Pure numpy/PIL/imageio frame composition + mp4 writing, with no praxis_sim, torch, or
molmo dependency. Used by the runnable `drive_neuron_yam.py` and by the internal
parity driver `internal/drive_molmo_yam.py`.
"""
from __future__ import annotations

import numpy as np

#: Sim control rate (Hz). 1 action row == 1 sim tick.
CONTROL_HZ = 15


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
