"""GATE 5 port-parity replay: feed recorded GATE-4 sim observations through the
Trainium engine and diff the [30,14] chunks.

The port's correctness contract (the behavioral gate) is matched-noise seed 0 vs the fp32
CPU reference (both seed the flow-noise on torch.Generator('cpu')). The recorded GPU
chunks were produced with torch.Generator('cuda') seed 0 -- a DIFFERENT RNG stream --
so a direct neuron-vs-GPU diff measures the CPU/CUDA noise-init gap (seed_variance.json:
different noise -> up to 1.41 action diff), not port fidelity. We therefore anchor on the
fp32 reference and also report *-vs-GPU to expose that the gap is shared (RNG-init), not
port-specific.

Usage (inside the DLC container):
  MOLMO_RUN=1 python gate5_replay.py --mode reference --out gate5_data/ref.npz
  MOLMO_RUN=1 python gate5_replay.py --mode neuron    --out gate5_data/neu.npz
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
# The runtime package lives in <repo>/molmoact (client/sim/internal is three levels down).
sys.path.insert(0, os.path.abspath(os.path.join(ROOT, "..", "..", "..", "molmoact")))
DATA = os.path.join(ROOT, "gate5_data")


def select_indices(n):
    return sorted(set([0, n // 2, n - 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["reference", "neuron"])
    ap.add_argument("--weights", default="/weights")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from molmoact_rt.engine import MolmoAct2Engine
    eng = MolmoAct2Engine(args.weights, mode=args.mode)
    t0 = time.time()
    eng.load()
    print(f"[{args.mode}] engine loaded+warmed in {time.time()-t0:.0f}s", flush=True)

    labels, chunks, gpu = [], [], []
    for npz in sorted(glob.glob(os.path.join(DATA, "*_parity.npz"))):
        ep = os.path.basename(npz).replace("_parity.npz", "")
        d = np.load(npz, allow_pickle=True)
        task = str(d["task"])
        n = d["state"].shape[0]
        for idx in select_indices(n):
            images = [d["top"][idx], d["left"][idx], d["right"][idx]]
            state = d["state"][idx].astype(np.float32)
            t1 = time.time()
            chunk = eng.predict(images, state, task, seed=0)
            labels.append(f"{ep}#{idx}")
            chunks.append(np.asarray(chunk, np.float32))
            gpu.append(np.asarray(d["gpu_chunk"][idx], np.float32))
            print(f"[{args.mode}] {ep}#{idx} ({time.time()-t1:.2f}s) "
                  f"shape={chunk.shape} finite={np.isfinite(chunk).all()}", flush=True)
    np.savez_compressed(args.out,
                        labels=np.array(labels),
                        chunks=np.stack(chunks),
                        gpu=np.stack(gpu))
    print(f"[{args.mode}] wrote {args.out} ({len(labels)} calls)", flush=True)


if __name__ == "__main__":
    main()
