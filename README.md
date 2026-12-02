# LISA: leaky-integrated spiking activity

LISA is a compact neural feature for intracortical brain-computer interfaces (iBCIs), computed by common average referencing, high-pass filtering at a corner set by a label-free metric (the spike-tracking signal-to-noise ratio, st-SNR), full-wave rectification and RC integration. In addition, this processing pipeline can easily be extended to the analog domain, meaning LISA can be sampled at 50 Hz with 12-bit resolution after integration. This will decrease the bandwidth 800-fold per channel (0.6 kbit/s instead of 480 kbit/s for broadband at 30 kHz and 16 bits).

https://github.com/user-attachments/assets/5e6f227c-432d-4052-823d-7c2706ed7346

This repository holds the software and hardware implementations of the paper *Spike tracking tunes a low-bandwidth analog feature for intracortical brain-computer interfaces*: the st-SNR and the corners, LISA and the baseline features, the decoders and statistics, and the design files, firmware and bench scripts of the single-channel circuit.

| Folder | Content |
|---|---|
| `lisa/` | the package: dataset readers (`lisa.io`), DSP on the CPU and the GPU, st-SNR (`spikes`, `tracking`, `psd`, `corners`, `spectra`), features (`features`, `windows`), decoding (`lisa.decoding`), statistics, circuit values |
| `scripts/` | command-line steps: st-SNR, Kilosort sort of Monkey N, features, decoding, collectors |
| `config/` | `paths.yaml` (data and results folders), the session tables `datasets.yaml` and the shipped LISA corners `corners.yaml` |
| `hardware/` | KiCad project, firmware and bench scripts of the circuit of Fig. 5 (`hardware/README.md`) |
| `images/` | the figure of this README |

## Installation

Python 3.10 (the code was developed and run on Linux):

```
pip install -r requirements.txt      # the versions used for the paper
```

GPU and CUDA: NVIDIA A100 40GB with PyTorch 2.8 and CUDA 12.8

Kilosort 4 (only to sort Monkey N): a separate environment with `pip install kilosort==4.1.7 h5py`.

## Data

Every recording is public and accessible:

| Key | Paper | Source | Archive | Size |
|---|---|---|---|---|
| `human` | Human (Fig. 1, S1) | Vanhoyland et al. 2025 | figshare, doi:10.6084/m9.figshare.28319411 (one session taken out of the archive, A2_FLASHSUPPRESSION) | 6.7 GB |
| `monkey_i` | Monkey I | O'Doherty et al. 2017 | Zenodo, doi:10.5281/zenodo.583331, and the per-session broadband records listed in `config/datasets.yaml` | 63 GB |
| `monkey_n` | Monkey N | Nason et al. 2021; FALCON M2 (Karpowicz et al. 2024) | DANDI Archive, Dandiset 000953 (draft version) | 14 GB |
| `monkey_lni` | Monkeys L + Ni | Brochier et al. 2018 | G-Node GIN, doi:10.12751/g-node.f83565 | 10 GB |
| `rat` | Rat | Petersen & Buzsaki 2020 | DANDI Archive, Dandiset 000059, version 0.250624.0444 | 2.8 TB |
| `mouse` | Mouse | Zempolich & Schneider 2026 | DANDI Archive, Dandiset 001259, version 0.261013.2200 | 147 GB |

## Configuration

`config/paths.yaml` sets where the data and the results are. By default, the files of each dataset go in `data/<dataset>/` inside the repository (for example `data/monkey_n/`) and every output goes below `results/`, so nothing needs to be set. To use other folders, edit this file: relative paths are taken from the repository folder, and absolute paths can point anywhere (for example to a larger disk for the 2.8 TB of the rat). `config/datasets.yaml` lists the sessions and decoded variables of each dataset, and `config/corners.yaml` holds the LISA corner of every decoded session, so the features and decoders can run without recomputing the st-SNR.

## Running

Each step is a script run from the repository root (`python -m scripts.<name> --help` lists its options). Every output goes below the results folder; the feature and decoding scripts keep existing files unless given `--overwrite`. The sessions of each step are listed in `config/datasets.yaml` (`fig1_session`, `corner_session`, `supp_fig_s2_sessions`), and the decoded sessions with their corners in `config/corners.yaml`. With the shipped corners, steps 3-5 need not wait for steps 1 and 2.

```
# 1. st-SNR
python -m scripts.sort_monkey_n <session>               # the Monkey N session of Fig. 1, in the Kilosort environment (GPU)
python -m scripts.spike_spectra <dataset> <session>     # the session of Fig. 1 of each dataset (CPU)
python -m scripts.st_snr_psd <dataset> <session>        # every session whose st-SNR is measured (CPU)
python -m scripts.st_snr_tracking <dataset> <session>   # GPU; with --sorted on the sessions of Fig. 1,
                                                        # --grid fine on the 30 Monkey I sessions of Supplementary Fig. S2

# 2. corners (CPU)
python -m scripts.st_snr_corners --fig1                 # rewrites config/corners.yaml unless --no-config
python -m scripts.st_snr_sorted
python -m scripts.st_snr_chronic

# 3. features (GPU), for each decoded session
python -m scripts.compute_features --dataset <dataset> --session <session> --features all
python -m scripts.compute_features --dataset <dataset> --session <session> --features lisa \
    --corner 150 200 300 400 500 600 800 1000 1400 1700 2000 3000 4000          # the corner sweep

# 4. decoding (GPU), with the decoders and features below
python -m scripts.decode --dataset <dataset> --session all --decoder <decoders> --feature <features>

# 5. collection (CPU)
python -m scripts.collect_corner_sweep
python -m scripts.collect_bars
python -m scripts.collect_ablation
python -m scripts.collect_fig4
```

The decoders and features of step 4:

- ridge and kernel ridge (`--decoder ridge krr`): `lisa lisa_tau25 lisa_tau50 lisa_tau200 lisa_tmis10 lisa_tmis20` and
  the corner sweep `lisa_hp150` to `lisa_hp4000`;
- LSTM and transformer (`--decoder lstm transformer`; `--workers 5` trains the five folds side by side on one GPU):
  `lisa sbp mand esa tcr tcr25` (Fig. 3b), `lisa_box sbp_rc mand_rc esa_rc tcr_rc tcr25_rc` (Fig. 4),
  `lisa_nocar lisa_carpost lisa_lp2000 lisa_lp3000 lisa_half lisa_square lisa_tau25 lisa_tau50 lisa_tau200 lisa_tmis10
  lisa_tmis20` (ablation), and `lisa_boxref` on the sessions that have that feature file.

Without a GPU, give `--backend cpu` to the feature and tracking scripts and `--device cpu` to the decoders (much
slower).

## Hardware

`hardware/` holds the KiCad project of the single-channel bench board, its component list, the firmware of the NUCLEO-H753ZI that reads it, the E96 resistor table of each recording's corner and the bench scripts (playback files from the public recordings, generator control, capture, comparison with software LISA, whole-session replay). See `hardware/README.md`.

![The circuit and the bench board](images/lisa_circuit.png)

*The circuit (Fig. 5b of the paper) and a 3D render of the bench board.*

## License

MIT (`LICENSE`). The recordings keep their own licenses (CC BY 4.0 for every dataset used here).

## Citation

An arXiv link to the paper will be added here.
