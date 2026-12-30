# IONIS — Training

PyTorch training and evaluation for the **IONIS** (Ionospheric Neural Inference System) propagation model.

## Status (December 2026)

- **V22-gamma is the published model, and it does not generalise to independent data.** The figures are below.
- **V28-Spectre is next and has not been trained yet.** It will learn from IONIS's cleaned data layer
  ([ionis-core](https://github.com/IONIS-AI/ionis-core)), including paths that were *not* heard, which V22 never saw.
- **Built so far:** the evaluation harness, and most of the training extract. The final test set was locked away
  before any training: 10% of station groups and a set of paths, from 1 June 2026 on.
- **Why the change:** V22 learned how strong a path is when it is heard, not whether it is open. See
  [issue #3](https://github.com/IONIS-AI/ionis-training/issues/3).

## Published model: V22-gamma

**IONIS V22-gamma + PhysicsOverrideLayer** — Production (Phase 4.0)
- 205,621 parameters (IonisGate architecture)
- 17 features: geography, time, solar depression, freq x dark cross-products
- Trained on 38.7M rows: WSPR (floor) + DXpedition 50x (rare paths) + Contest (ceiling)
- PhysicsOverrideLayer: deterministic clamps at inference: high bands at night (Rules A and B) and low bands in daylight (Rule C, D-layer absorption)
- Config-driven: `versions/v22/config_v22.json`

| Test | Pearson | RMSE |
|---|---|---|
| Held-out split of the training sources (measures fit) | +0.459 | 0.835σ |
| PSK Reporter, never used in training (8,366,893 paths) | **+0.021** | about 10 dB |
| 3Y0K Bouvet Island, March 2026, RBN (548 paths) | **−0.05** | 9.8 dB (predicting the mean: 8.5 dB) |
| 3Y0K Bouvet Island, March 2026, PSK Reporter (6,416 paths) | **−0.18** | 12.7 dB (predicting the mean: 7.4 dB) |

V22 shows no useful skill on any of the independent tests. Details are in
[issue #5](https://github.com/IONIS-AI/ionis-training/issues/5).

| Rule-based tests and sensitivity | Value |
|--------|-------|
| KI7MT | 17/17 (with PhysicsOverrideLayer) |
| TST-900 | 9/11 |
| SFI sidecar | +0.482σ benefit |
| Kp sidecar | +2.81σ storm cost |

The training-split and sensitivity figures are the recorded training run's, as stored in `versions/v22/ionis_v22_gamma_meta.json` (`val_pearson`, `val_rmse`, `sfi_benefit`, `storm_cost`).

## Repository Structure

```
ionis-training/
├── pipeline/           # V28: the evaluation harness, the training extract and the run launcher
│   ├── ionis_eval/    # Splits, sealed test set, metrics, baselines, confidence intervals
│   ├── ionis_extract/ # The frozen training extract, read from silver
│   ├── ionis-run      # Starts a recorded training run
│   └── tests/
├── versions/           # Self-contained version folders
│   ├── v22/           # V22-gamma production (locked)
│   ├── v20/           # V20 (archived)
│   ├── common/        # Shared training infrastructure (model.py, train_common.py)
│   └── v23-v27/       # Experimental (none replaced V22)
├── scripts/           # Shared utilities
│   ├── signature_search.py    # kNN search over 93.6M signatures
│   ├── voacap_batch_runner.py # VOACAP comparison harness
│   └── coverage_heatmap.py    # Grid coverage visualization
├── tools/             # Development and validation tools
├── results/           # Validation results
└── README.md          # This file
```

Each version folder is self-contained:
```
versions/v22/
├── train_v22.py                    # Training script
├── model.py                        # IonisGate architecture (locked)
├── physics_override.py             # PhysicsOverrideLayer (deterministic)
├── config_v22.json                 # All hyperparameters
├── ionis_v22_gamma.safetensors     # Model checkpoint (805 KB)
├── ionis_v22_gamma_meta.json       # Training metadata
└── tests/                          # KI7MT + TST-900 test suite
```

## Architecture

```
IonisGate (205,621 params)
├── Trunk: 15 geography/time features → 512 → 256
│   (distance, freq_log, hour_sin/cos, az_sin/cos, lat_diff, midpoint_lat,
│    season_sin/cos, vertex_lat, tx/rx_solar_dep, freq_x_tx/rx_dark)
├── Base Head: 256 → 128 → 1 (baseline SNR)
├── Sun Scaler Head: 256 → 64 → 1 (geographic gate)
├── Storm Scaler Head: 256 → 64 → 1 (geographic gate)
├── Sun Sidecar: MonotonicMLP (SFI → SNR boost)
├── Storm Sidecar: MonotonicMLP (Kp → SNR penalty)
└── PhysicsOverrideLayer (post-inference, deterministic):
    IF freq >= 21 MHz AND both endpoints < -6° solar → clamp to -1.0σ
```

**Key innovation:** Gated monotonic sidecars enforce physics constraints (SFI+, Kp-) while allowing geographic modulation of sensitivity. The PhysicsOverrideLayer adds a deterministic post-inference clamp for high-band night closure that the neural network cannot learn from data alone.

## The V28 pipeline

- **Evaluation** ([`pipeline/ionis_eval/`](pipeline/ionis_eval/)): the same scoring for every model and baseline,
  compared with climatology and persistence, with confidence intervals and scores by region and condition. It
  reproduces the recorded results of V22's five seeds exactly. The split design is in [SPLITS.md](pipeline/ionis_eval/SPLITS.md).
- **Training extract** ([`pipeline/ionis_extract/`](pipeline/ionis_extract/)): *Tier A* holds one row per trial,
  heard, not heard or unknown; *Tier B* holds one row per decoded WSPR report. Sealed stations and paths are removed
  before training data is read.
- **Solar values are the final, corrected ones,** so V28's results will be a hindcast, not a forecast.

## Quick Start

### Prerequisites
- Python 3.10+ with PyTorch 2.x
- A ClickHouse server holding the tables below (needed only to reproduce training)
- Required tables: `wspr.signatures_v2_terrestrial`, `rbn.dxpedition_signatures`, `contest.signatures`

### Validate (no ClickHouse needed)
```bash
uv tool install ionis-validate
ionis-validate test              # 28 graded: KI7MT 17/17, TST-900 9/11
ionis-validate predict \
    --tx-grid DN46 --rx-grid JN48 --band 10m \
    --sfi 150 --kp 2 --hour 2 --month 2 --day-of-year 45
```

### Reproduce V22-gamma (requires ClickHouse)
```bash
cd versions/v22
python train_v22.py          # ~4h on M3 Ultra (MPS)
```

## Data Sources (V22-gamma)

| Source | Table | Rows | Purpose |
|--------|-------|------|---------|
| WSPR | `wspr.signatures_v2_terrestrial` | 93.6M | Floor (-28 dB) |
| DXpedition | `rbn.dxpedition_signatures` | 260K (x50 upsample) | Rare paths (152 DXCC) |
| Contest | `contest.signatures` | 5.7M | Ceiling (+10 dB SSB) |

## Related Repositories

| Repository | Purpose |
|------------|---------|
| [ionis-core](https://github.com/IONIS-AI/ionis-core) | The data spec, schemas, silver build and checks |
| [ionis-apps](https://github.com/IONIS-AI/ionis-apps) | Go data ingesters |
| [ionis-cuda](https://github.com/IONIS-AI/ionis-cuda) | CUDA signature engine |
| [ionis-validate](https://github.com/IONIS-AI/ionis-validate) | Model validation suite (PyPI) |
| [ionis-hamstats](https://github.com/IONIS-AI/ionis-hamstats) | ham-stats.com publishing |
| [ionis-docs](https://github.com/IONIS-AI/ionis-docs) | Documentation site |

## License

GPLv3 — See [COPYING](COPYING) for details.

## Author

Greg Beam, KI7MT
