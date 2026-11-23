# Downscaled CA3 Tuning

[![arXiv](https://img.shields.io/badge/arXiv-2609.16429-b31b1b.svg)](https://arxiv.org/abs/2609.16429)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)

Code and data for the paper:

> Joseph A. Kilgore, Jeffrey D. Kopsick, Zahin Ahmed, Giorgio A. Ascoli, Gina C. Adam.
> **Scaled Hippocampus-inspired Neural Networks on Neuromorphic Memristive Hardware.**
> arXiv:2609.16429 (2026).

This repository holds:

- every tuning study behind the paper
- the best network from each study
- the hardware mapping of the final network
- the physical-hardware and simulated-hardware runs
- the notebooks that turn this data into the paper's figures

It also contains the code used to produce all of the above.

---

## Contents

- [Overview](#overview)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [Data](#data)
- [Reproducing the figures](#reproducing-the-figures)
- [Code](#code)
- [Notes](#notes)
- [Citation](#citation)
- [License](#license)

---

## Overview

The paper builds a small spiking network inspired by the rodent CA3 that keeps the resting-state dynamics of the full-scale network. It then runs that network on memristor hardware.

```mermaid
flowchart LR
    A["Full-scale CA3<br/>8 neuron types<br/>(CARLsim6, Izhikevich)"] --> B["Downscaling + Optuna tuning<br/>0.1 / 0.01 / 0.0001 scale"]
    B --> C["Reduced complexity<br/>3–8 neuron types"]
    C --> D["Final network<br/>3 types, 178 neurons<br/>17,996 synapses"]
    D --> E["Greedy mapping<br/>31 kernels (25×25)<br/>18,316 memristors"]
    E --> F["Daffodil platform<br/>physical board"]
    E --> G["Daffodil platform<br/>simulated board"]
    D --> H["CARLsim"]
    F & G & H --> I["Comparison<br/>Figs 5–6"]
```

1. **Downscaling.**
   - Starting from the full-scale CA3 model (8 neuron types), populations scale by *a*^(2/3) and synapses by *a*.
   - Optuna then tunes background currents, conductances and inhibitory population sizes, using the NSGA-II sampler, so each downscaled network matches full-scale behaviour.
   - Each trial is scored by a four-part objective: O = 0.4·activity + 0.4·periodicity + 0.1·firing rate + 0.1·connectivity change.
2. **Reducing complexity.** The same tuning is repeated at 0.0001 scale with 3 to 8 neuron types, 10 repeats each.
3. **Mapping.** The final 3-type network (Pyramidal, Basket, MFA ORDEN) is placed onto 25×25 memristor kernels with a greedy block-placement algorithm.
4. **Hardware.** The mapped network runs on the Daffodil FPGA/memristor platform, both physically and on a simulated board. Its activity is compared against the CARLsim run.

**Best network at each scale:**

| Scale | Study | Trials | Best trial | Score |
| --- | --- | --- | --- | --- |
| 0.1 | `0_10_full_net_00` | 5,000 | 4873 | 0.9298 |
| 0.01 | `optuna_final_0_01` | 4,000 | 1647 | 0.8941 |
| 0.0001 | `0_0001_full_net_00` | 5,000 | 4635 | 0.8667 |
| 0.0001, 3 types (final hardware network) | `CA3_0_0001_3_groups_18` | 5,000 | 4445 | 0.9201 |

**Final hardware network:**

- **Neurons:** 160 Pyramidal + 6 Basket + 12 MFA ORDEN = 178.
- **Synapses:** 17,996 in CARLsim.
- **Hardware:** 18,316 devices across 31 kernels.

---

## Repository layout

```text
.
├── data/                     Study databases (.db) and run archives (.zip), stored with Git LFS
│   └── Network Parameters.xlsx   Supplementary Tables 1–4 (one tab per table)
├── notebooks/                Analysis notebooks (Colab) that produce the figures
├── code/
│   ├── ca3-tuning/           Optuna + CARLsim6 tuning pipeline
│   ├── hardware-mapping/     CARLsim network reader + greedy hardware mapping
│   └── daffodil-lib/         Daffodil hardware library + scripts that ran the network on hardware
├── unpack_data.py            Unpacks data/ into the folder layout the notebooks expect
└── LICENSE
```

---

## Quick start

### 1. Clone with the data

The `.db` and `.zip` files are stored with [Git LFS](https://git-lfs.com/) (about 1.7 GB):

```bash
git lfs install
git clone https://github.com/ADAM-Lab-GW/Downscaled-CA3-Tuning.git
cd Downscaled-CA3-Tuning
git lfs pull
```

### 2. Set up Python

The tuning code and the notebooks use Python 3.12:

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r code/ca3-tuning/requirements3_12.txt
pip install seaborn openpyxl jupyter
```

[`SimLogger`](https://pypi.org/project/SimLogger/) (included in the requirements) is a small logging package used by both the tuning code and the notebooks.

### 3. Unpack the data

The notebooks were written for Google Colab, with the data in Google Drive at `/content/drive/My Drive/data/`. `unpack_data.py` recreates that layout locally:

```bash
python unpack_data.py                 # everything (several GB once extracted)
python unpack_data.py --only CA3_01   # or just the archives you need
```

Everything goes into `unpacked/`, which is git-ignored. Then, in a notebook:

1. Skip the `drive.mount(...)` cell.
2. Replace `/content/drive/My Drive` with the absolute path to `unpacked`.

### 4. Look at a result without running anything

Each archive also contains the rendered figures (`.png`/`.svg`) from the original analysis. For example, `0_10_full_net_00_4873/full_raster_colored.png` is the raster of the best 0.1-scale network.

---

## Data

### Archives and databases

| File | Contents |
| --- | --- |
| `full-scale-CA3.zip` | Full-scale CA3 simulation: `spikes.csv`, `voltage.csv` and summary plots |
| `0_10_full_net_00.db` | 0.1-scale Optuna study (5,000 trials) |
| `0_10_full_net_00_4873.zip` | Best 0.1-scale trial (4873) |
| `optuna_final_0_01.db` | 0.01-scale study (4,000 trials) |
| `optuna_final_0_01_1647.zip` | Best 0.01-scale trial (1647) |
| `0_0001_full_net_00.db` | 0.0001-scale study (5,000 trials) |
| `0_0001_full_net_00_4635.zip` | Best 0.0001-scale trial (4635) |
| `net_tuning_reduced_groups_part1.zip`, `net_tuning_reduced_groups_part2.zip` | Reduced-complexity studies: 3–8 neuron types × 10 repeats, `no_control` variants, and the final 3-type network. **Both parts are needed**; together they form one `net_tuning_reduced_groups/` folder. |
| `CA3_01.zip` | Final network on the **physical** Daffodil board: spikes and voltages per group, kernel conductance maps (`CA3_01_combined_kernels/`), base-current heatmaps, and analysis plots |
| `prek-12_postk-1_fallk-5_ieprek-5_iepostk-1_a-099_t-5000_d-099_btf-1000_01.zip` | Same mapping on the **simulated** Daffodil board (`greedy/`). `exact/` holds a reference mapping with one device per synapse. |
| `connection_mapping_final.zip` | Snapshots of the greedy block-placement process (heatmaps and histograms) |
| `final_stats_network_tuning.zip` | Summary statistics for CARLsim, the simulated board and the physical board (`stats_carlsim.pkl`, `stats_simulated.pkl`, `stats_hardware.pkl`), plus the comparison figures |
| `Detailed_reram.zip` | ReRAM programming and read measurements on kernel 3: 90 conductance levels × 64 reads |
| `Network Parameters.xlsx` | Supplementary Tables 1–4 |
| `optuna_final_0_10.db`, `optuna_final_0_10_0801.zip`, `optuna_final_0_0001.db` | Earlier 0.1 and 0.0001 studies, superseded by the `*_full_net_00` studies. Kept for completeness. |

### Naming conventions

- **`<study>`:** an Optuna study name. It matches the `.db` file name. Examples: `0_10_full_net_00` is the 0.1-scale study with all 8 neuron types; `CA3_0_0001_5_groups_03` is repeat 03 of the 0.0001-scale study with 5 neuron types.
- **`<study>_<TTTT>`:** the output folder for trial `TTTT` of that study. The folder kept in the archives is generally the study's best trial.
- **`no_control`:** Optuna did *not* control inhibitory population sizes or conductances.
- **`prek-12_postk-1_fallk-5_ieprek-5_iepostk-1_a-099_t-5000_d-099_btf-1000_01`:** greedy-mapping settings:
  - `prek`/`postk`: 12×1 Pyramidal blocks
  - `fallk`: fallback to 5×1 blocks
  - `ieprek`/`iepostk`: 5×1 inhibitory→excitatory blocks
  - `a`: acceptance fraction 0.99
  - `t`: 5,000 tries
  - `d`: decay 0.99
  - `btf`: 1,000 blocks before fallback
  - final `_01`: run 01
- **Neuron group indices** (in CARLsim outputs and pickles): 0 Pyramidal, 1 Axo-axonic, 2 Basket, 3 Basket CCK+, 4 Bistratified, 5 Ivy, 6 MFA ORDEN, 7 QuadD-LM. Reduced networks renumber the groups they keep in this same order. For example, the 3-type network uses 0 Pyramidal, 1 Basket, 2 MFA ORDEN.

### Inside a trial folder

Each trial folder (e.g. `0_10_full_net_00_4873/`) contains the saved Python objects and plots for that trial. The time-stamped pickles are:

| File pattern | Contents |
| --- | --- |
| `*_params_*.pkl`, `*_base_params_*.pkl` | `Params` objects for the tuned network and the scaled starting network: `groupInfo`, `connInfo`, `simTime`, `firing_rate` |
| `*_score_*.pkl` | Weighted objective terms: `{'silence', 'periodicity', 'firing', 'change'}`. The total score is their sum. `silence` is the activity term. |
| `*_firingScore_*.pkl`, `*_firingRate_*.pkl` | Firing-rate score and firing rate (Hz) per group |
| `*_change_score_dict_*.pkl` | Connection-probability score per `(pre, post)` group pair |
| `*_freq_score_dict_*.pkl`, `*_power_*.pkl`, `*_freqs_*.pkl`, `*_log-log_fit_*.pkl` | Periodicity analysis: power spectrum and theta/beta/gamma scores |
| `*_firings_*.pkl` | All spikes, as `(groupId, neuronId, time_ms)` tuples |
| `*_all_avg_v_*.pkl`, `*_activityBins_*.pkl` | Mean voltage and binned activity per group |
| `representative_voltages.csv` | Voltage trace of one representative neuron per group |

The raw CARLsim outputs (`detailed_spikes.csv`, `voltages.csv`, `firing_rates.csv`, `network.dat`) are kept for the final 3-type network, in `net_tuning_reduced_groups/CA3_0_0001_3_group_18/`. For most other trials they were deleted during tuning to save space (`--reduce_space`).

### Loading examples

**An Optuna study:**

```python
import optuna
study = optuna.load_study(study_name="0_10_full_net_00",
                          storage="sqlite:///data/0_10_full_net_00.db")
print(study.best_trial.number, study.best_value)   # 4873 0.9298...
df = study.trials_dataframe()
```

**A trial's pickles.** The `Params` class must be importable first, because the pickles were saved from a script run as `__main__`:

```python
import sys, pickle
sys.path.insert(0, "code/ca3-tuning/scripts")
from optuna_scaled_nets import Params

params = pickle.load(open("unpacked/data/net_tuning/0_10_full_net_00_4873/"
                          "0_10_full_net_00_4873_params_2025-11-02_19-03-02.pkl", "rb"))
print({g: info["pop"] for g, info in params.groupInfo.items()})
```

**The CARLsim and hardware comparison statistics:**

```python
import pickle
stats = {k: pickle.load(open(f"unpacked/data/final_stats_network_tuning/stats_{k}.pkl", "rb"))
         for k in ("carlsim", "simulated", "hardware")}
stats["hardware"]["s_ts"]     # Tiesinga-Sejnowski synchrony per group
stats["hardware"]["gini"]     # Gini coefficient per group
# other keys: ISI, total_spikes, total_synapses, total_synaptic_events,
#             prob_scores, firing_score, periodicity_score, activity_score
```

---

## Reproducing the figures

Notebook names refer to files in `notebooks/`. Paths in the "Data" column are relative to `unpacked/data/` after running `unpack_data.py`.

| Paper item | Data | Notebook |
| --- | --- | --- |
| Fig 1a; Fig 2 (full scale) | `full-scale-CA3/` | `Full Scale Trial Deep Analysis` |
| Fig 2 (0.1, 0.01, 0.0001); Supp Figs 1–4 | `net_tuning/<study>_<trial>/` for 4873, 1647 and 4635 | `Trial Deep Analysis`. Set `baseSimTag` and `trial` near the top. |
| Supp Fig 5 (convergence) | `net_tuning/*.db` | `Trial Deep Analysis` |
| Supp Fig 6 (repeat-trial correlations) | *not yet included* | `repeat_trial_analysis` |
| Fig 3a–h; Supp Fig 7; Supp Table 1 (reduced-type columns) | `net_tuning_reduced_groups/` | `Scaling Reduced Complexity Trends` |
| Fig 4d (write/read error) | `daffodil/retention_reram/Detailed_reram/` | `retention` |
| Fig 4e (stuck-device block) | `daffodil/CA3_01/` | `Daffodil Trial Deep Analysis` |
| Fig 4f–h; Supp Fig 13 (blocking process) | `daffodil/connection_mapping_final/` | — |
| Fig 4i–j; Supp Fig 14 (kernel maps) | `daffodil/CA3_01/CA3_01_combined_kernels/`, `daffodil/prek-12_…_01/` | `Daffodil Trial Deep Analysis` |
| Figs 5–6; Supp Figs 8–9 | `final_stats_network_tuning/` | `Simulator_final_comparison` |
| Supp Fig 11 (13-neuron toy network) | network and mapping in `code/daffodil-lib/data/mappings/small_custom/` (run outputs *not yet included*) | — |
| Supp Fig 12 (greedy mapping algorithm) | — | `code/hardware-mapping/scripts/connection_generator.py` |
| Supp Tables 1–4 | `data/Network Parameters.xlsx` | — |

**Supporting notebooks.** Some of these read intermediate data folders that are not included here. They are kept for transparency:

- `Synchrony Analysis`
- `3 group combinations analysis`
- `scaling_breakdown`
- `CARLsim_conn`
- `Picking connections`
- `Daffodil_data_plotting`
- `Daffodil_data_plotting_understand_vmm`
- `Daffodil Scaled Tuned Network Analysis`
- `Copy of Trial Deep Analysis`

---

## Code

### `code/ca3-tuning/`: network definition and tuning

These files are a snapshot of [`ADAM-Lab-GW/DG_simulation`](https://github.com/ADAM-Lab-GW/DG_simulation) at branch `ca3-tuning`, commit `849d0cc`, the version used for the tuning runs. See [its README](code/ca3-tuning/README.md) for details.

| File | Purpose |
| --- | --- |
| `scripts/networkParams.py` | Full-scale CA3 model (`getCA3FullScale`: populations, Izhikevich parameters, connection probabilities and conductances) and scaling |
| `scripts/optuna_scaled_nets.py` | Optuna driver. For each trial it writes a CARLsim config, runs the simulation, scores the output and logs results. It also defines `Params`. |
| `scripts/objective.py` | Objective terms: activity, periodicity (theta/beta/gamma power), firing rate, connection change |
| `scripts/networkFileUtils.py` | Readers for CARLsim outputs |
| `src/main_DG_simulation.cpp`, `src/config_parser.h`, `src/simConfig.h` | CARLsim6 program that builds and runs a network from a config file |
| `CMakeLists.txt`, `runBuild.sh` | Build scripts. Requires [CARLsim6](https://github.com/UCI-CARL/CARLsim6) (6.1). |

**Build** (see `code/ca3-tuning/README_DG_simulation.md` for the environment variables):

```bash
cd code/ca3-tuning
./runBuild.sh            # builds the DG_simulation executable against CARLsim6
```

**Tune.** For example, a 3-type, 0.0001-scale study (from `shellScripts/RONIN_test_job.sh`):

```bash
python3 ./scripts/optuna_scaled_nets.py \
    --control_background_currents --control_stimulation_current --reduce_space \
    --sampler NSGAIISampler --NSGAII_population 100 --control_conductance 0.5 2.0 \
    -s <study_name> --trials 5000 --scale 0.0001 \
    --limit_groups 0 2 6 --control_group_size 2 6
```

- **`--limit_groups`:** chooses which of the 8 neuron types to keep. Here 0, 2 and 6 are Pyramidal, Basket and MFA ORDEN; omit it for the full 8-type network.
- **`--control_group_size`:** lets Optuna resize those groups.
- **`--scale`:** sets the downscaling factor.

Run `python3 ./scripts/optuna_scaled_nets.py --help` for all options.

### `code/hardware-mapping/`: CARLsim → Daffodil mapping

[Details](code/hardware-mapping/README.md).

- **`.dat` reader/writer:** `scripts/simulation.py` reads and writes CARLsim6 `network.dat` files.
- **Greedy block placement:** `scripts/connection_generator.py` (Supp Fig 12).
- **Mapping driver:** `scripts/generate_hw_mappings.py` turns a `network.dat` into one kernel-mapping CSV per connection, plus a `mapping_notes.txt` with densities, block counts and tile usage.

Settings for the final network, as recorded in its `mapping_notes.txt`:

```bash
cd code/hardware-mapping
python scripts/generate_hw_mappings.py <path>/CA3_0_0001_3_group_18/network.dat \
    --seed 2 --pre-k 12 --post-k 1 --inh-exc-pre-k 5 --inh-exc-post-k 1 --fallback-k 5 \
    --min-accept-frac 0.99 --decay 0.99 --max-tries 5000 --blocks-to-fallback 1000 \
    --exact-inhibitory
```

The mapping used in the paper is in `code/daffodil-lib/data/complete_net_map/`. It is identical to the mapping CSVs in the `prek-12_…_01` archive.

### `code/daffodil-lib/`: running on the Daffodil platform

This is a snapshot of the Daffodil Python library: board control, device models and an SNN layer. For this work it was extended with:

- Izhikevich neurons (forward Euler)
- conductance-based synapses
- stuck-device current subtraction

| Script | What it runs |
| --- | --- |
| `examples/snn_tuned_3_group_advanced_hw_delayed_exact_inh.py` | Final network on the **physical** board. The run in `CA3_01` used `full_run.sh`. |
| `examples/snn_tuned_3_group_advanced_sim_delayed_exact_inh.py` | The same network on the **simulated** board (`Daffodil_Sim`) |
| `examples/snn_tuned_2_group_advanced_sim_delayed.py` with `exact_small_network.sh` | 13-neuron toy network |
| `examples/retention_reram.py` | ReRAM programming/read characterisation |
| `examples/hw_measure/` | 12×1 and 5×1 block test networks |

Physical-board run, from `full_run.sh`:

```bash
sudo python3 ./examples/snn_tuned_3_group_advanced_hw_delayed_exact_inh.py \
    --datadir ./data/CA3_01 --skip_init --skip_break --runtime 3000 \
    --inputdir ./data/complete_net_map
```

The physical board needs a PYNQ FPGA with the Daffodil PCB (`pynq_env.sh`). The simulated board runs on any machine.

---

## Notes

- **Superseded files.**
  - `optuna_final_0_10.db`, `optuna_final_0_10_0801.zip` and `optuna_final_0_0001.db` are earlier studies; the `*_full_net_00` studies replace them.
  - `code/daffodil-lib/data/mappings/CA3_0_0001_3_groups_18_4445/` maps an earlier instantiation of the final network (18,183 synapses). The hardware results use `complete_net_map/`.
- **Two instantiations of the final network.**
  - `CA3_0_0001_3_groups_18_4445/` is the original tuning trial.
  - `CA3_0_0001_3_group_18/` is the network that was saved as `network.dat` (17,996 synapses) and mapped to hardware.
  - Both use the same tuned parameters and the same neuron counts.
- **Simulation length.** Tuning runs are 5 s of simulated time. Hardware runs are 3 s.

---

## Citation

```bibtex
@article{kilgore2026scaled,
  title   = {Scaled Hippocampus-inspired Neural Networks on Neuromorphic Memristive Hardware},
  author  = {Kilgore, Joseph A. and Kopsick, Jeffrey D. and Ahmed, Zahin and Ascoli, Giorgio A. and Adam, Gina C.},
  journal = {arXiv preprint arXiv:2609.16429},
  year    = {2026}
}
```

---

## License

- **This repository:** BSD 3-Clause; see [LICENSE](LICENSE).
- **`code/ca3-tuning/`:** BSD 3-Clause; see [its LICENSE](code/ca3-tuning/LICENSE).
- **`code/daffodil-lib/`:** BSD 2-Clause; see [its LICENSE](code/daffodil-lib/LICENSE).
