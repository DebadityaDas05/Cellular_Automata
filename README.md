# Elementary Cellular Automata — Binary Rule Mixing Study

Clean, reproducible research codebase comparing **Mode 1 (one-shot injection)** and **Mode 2 (persistent & uniform multi-column mixing)** across all **88 minimal representative ECAs** (88 × 87 = 7,656 directed pairs), both synchronously and asynchronously.

## Folder Structure

```text
Approach 2/
├── config.yaml                 # Mode 1 & shared configuration
├── src/
│   ├── shared/                 # Core engine reused by all modes
│   │   ├── rules.py            # 88 minimal reps, symmetry orbits, 8-bit LUTs
│   │   ├── simulator.py        # Vectorized sync & async (alpha + random-seq) engine
│   │   └── metrics.py          # H1, H4/4, Δh, zlib, spread width, KM / RMST
│   ├── mode1/                  # Mode 1: One-shot injection (t=0→1 only, k=1..15)
│   │   ├── pipeline.py         # Full 88×87 sync + gate + async pipeline
│   │   └── visualize.py        # Mode 1 figures & on-demand single-pair renderer
│   └── mode2/                  # Mode 2: Persistent & uniform mixing (constant N=1024)
│       ├── mode2.py            # m=1 single col + d=64..2 uniform + equalized async
│       ├── async_mode2_mix.py  # 39 robust bases × 87 foreign rules async mixing
│       ├── build_explorer.py   # SQLite DB, 88 sprite sheets, offline HTML explorer
│       ├── visualize_mode2.py  # Mode 2 sync comparison & emergent pairs plots
│       └── visualize_async_mix.py
├── tests/
│   ├── verify_core.py          # Light-cone, worker shortcut & async FP tests
│   └── verify_mode2.py         # Mode 2 exactness tests
└── results/
    ├── mode1/                  # Mode 1 tables, manifest & figures/
    ├── mode2/                  # Mode 2 tables, async_mix/, explorer/ & figures/
    └── _archive/               # Earlier smoke/bench runs & superseded N=512 baseline
```

## Quick Links
- **Offline Searchable Spacetime Explorer (all 7,656 directed pairs):** `results/mode2/explorer/index.html`
- **SQLite Database (all Mode 1 & Mode 2 tables):** `results/mode2/explorer/ca_database.sqlite`
- **88 Lossless Mode 2 Sprite Sheets (`m = 1`):** `results/mode2/explorer/sheets/`

## Common Commands

```powershell
# Verification tests
python -m tests.verify_core
python -m tests.verify_mode2

# Mode 1 (one-shot injection)
python -m src.mode1.pipeline --all --workers 14
python -m src.mode1.visualize --pair 110 184 --k 5 --seed 0

# Mode 2 (persistent column, uniform d=64..2, equalized async, all at N=1024)
python -m src.mode2.mode2 --workers 14
python -m src.mode2.async_mode2_mix --horizon 500 --seeds 8 --workers 14
python -m src.mode2.build_explorer
python -m src.mode2.visualize_mode2
python -m src.mode2.visualize_async_mix
```
