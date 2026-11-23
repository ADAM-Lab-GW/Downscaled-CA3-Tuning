# Hardware mapping (CARLsim → Daffodil)

This folder reads a saved CARLsim6 network (`network.dat`) and generates the kernel mappings used to place it on the Daffodil memristor crossbars (25×25 kernels). Snapshot of the `carlsim-simulation-editor` project.

| File | Purpose |
| --- | --- |
| `scripts/simulation.py`, `group.py`, `synapse.py` | Read, edit and save CARLsim6 `.dat` network files |
| `scripts/connection_generator.py` | Greedy block placement (`greedy_connection_generator`), full and exact generators, CSV export |
| `scripts/generate_hw_mappings.py` | End-to-end driver: `.dat` → per-connection mapping CSVs + `mapping_notes.txt` |
| `Repeatable_Daffodil_Connection_Generator.ipynb` | Notebook version of the same procedure |
| `scripts/main.py`, `scripts/largeLoad.py` | Small examples of editing `.dat` files |
| `data/networkHW.dat` | Small example network (117 inputs → 9 outputs) |

The large demo networks used by `largeLoad.py` (`data/networkZ*.dat`) are not tracked.

## Settings used in the paper

From `code/daffodil-lib/data/complete_net_map/mapping_notes.txt`:

```bash
python scripts/generate_hw_mappings.py <CA3_0_0001_3_group_18>/network.dat \
    --seed 2 --pre-k 12 --post-k 1 --inh-exc-pre-k 5 --inh-exc-post-k 1 --fallback-k 5 \
    --min-accept-frac 0.99 --decay 0.99 --max-tries 5000 --blocks-to-fallback 1000 --exact-inhibitory
```

- **Pyramidal-involved connections:** placed greedily in 12×1 blocks, falling back to 5×1. Inhibitory→Pyramidal connections start at 5×1.
- **Dense connections** (density ≥ 0.97, e.g. Basket→Pyramidal): fully connected blocks.
- **Inhibitory→inhibitory connections:** placed exactly, one device per synapse.

Result: 31 kernels with 18,316 of 19,375 devices used.

Run `python scripts/generate_hw_mappings.py --help` for every option.
