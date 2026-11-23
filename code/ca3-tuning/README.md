# CA3 tuning pipeline

This folder holds the CA3 tuning files from [`ADAM-Lab-GW/DG_simulation`](https://github.com/ADAM-Lab-GW/DG_simulation), branch `ca3-tuning`, commit `849d0cc` (2025-12-16). That commit was the latest one in use while the paper's tuning runs were made. The upstream build and usage instructions are in [README_DG_simulation.md](README_DG_simulation.md).

A later commit on that branch (`5708f36`, 2026-06-04) changes two things in `src/main_DG_simulation.cpp`:

- It switches integration from `RUNGE_KUTTA4, 5` to `FORWARD_EULER, 1`.
- It saves `network.dat` at the end of each run. The `network.dat` files in the data archives were produced by a build that included this save call.

See the top-level [README](../../README.md) for how these scripts fit into the paper.
