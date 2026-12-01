# Benchmarking

All numbers measured on a `trn3.48xlarge` NeuronCore. See the README model card for the
contract, limitations and framing.

## Behavioral gate (correctness)

With matched flow-matching noise, the compiled `neuron` pipeline reproduces the fp32 CPU
`reference` oracle's `[30, 14]` chunk to **max|Δ| = 0.0113 ≤ 0.02** (bf16 tolerance), measured
on a Trainium host. The two modes share the same code path; the flow noise is pinned CPU-side
so the comparison is exact.

## Latency

| mode | latency | notes |
|------|---------|-------|
| `neuron` warm | p50 ≈ 383 ms · p99 ≈ 408 ms | per policy call, one session |
| `neuron` cold | ≈ 60 s | first-call compile, then cached NEFFs |
| `reference` (CPU fp32) | ≈ 2–4 s | oracle, runs anywhere |

## Closed-loop (bimanual YAM sim)

The Neuron engine drives the simulated bimanual YAM in a true closed loop
(`../client/sim/drive_neuron_yam.py`): render → `[30,14]` → `step_joints` → physics → next
frame, at in-loop p50 ≈ 383 ms/call. Task success on the synthetic-texture YAM scene is low
and labeled **visual-OOD**: the scene is not the real-cell camera appearance the policy
trained on. This validates the port's wiring and latency, not real-world task success.

## LIBERO (Franka single-arm)

`allenai/MolmoAct2-LIBERO` run closed-loop through the LIBERO simulator via the same engine
(`../client/sim/libero_eval.py`), to exercise the generalized wiring on the Franka single-arm contract
(8-D proprio, 2 cameras, `[10, 7]` delta-EEF). On the **GPU Franka LIBERO** reference run this
scores **spatial 98.6%** and **object 100%** — one SUCCESS episode per task across the spatial
(top two rows) and object (bottom two rows) suites:

![MolmoAct2-LIBERO — GPU Franka LIBERO, spatial 98.6% / object 100%](libero_success_grid.png)

[Full grid clip — 20 tiles, all SUCCESS ›](libero_grid_spatial_object_5x4.mp4)

The paper's headline 97.2% is the upstream full-protocol number; the numbers above are the GPU
reference run on the spatial and object suites via a reimplemented harness and should be read
as such, not as the upstream result.
