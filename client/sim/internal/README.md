# Internal parity tooling (not runnable from this repo)

These scripts are the internal parity tooling used to validate the Trainium port against the
GPU reference — the method behind the benchmarking fidelity claims. `drive_molmo_yam.py` drives
the bimanual-YAM sim with the GPU MolmoAct2 policy and records per-call observations/actions;
`gate5_replay.py` replays those recorded episodes through `molmoact_rt.engine` and diffs the
chunks. They require the internal GPU policy code (`policy_impl`, supplied via `MOLMO_GPU_CODE`)
and recorded episodes (`gate4_summary.json`, `gate5_data/*.npz`) that are **not shipped here**,
so they are **not runnable from this repo alone**. They are included as provenance / audit trail
only. The externally runnable sim lives one level up in [`../`](../) (see [`../README.md`](../README.md)).
