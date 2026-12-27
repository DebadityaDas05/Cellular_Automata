# Multi-Class Sequential (Cascaded) Mixing of Elementary Cellular Automata

Isolated extension of the binary mixing study (`Approach 2`). **No existing files outside `multiclass/` are modified**; prior Mode 2 results are accessed read-only.

## Concept: Branch-and-Inject Rule-Map Layering
Spatially mixing rules `A` and `B` does **not** collapse them into a single 8-bit ECA rule. The mixture `M1 = (A + B)` is represented exactly by its column rule map `R1[0..1023]`.

- **Stage 2 (Ternary `M1 → M2`):** Evolve `M1` (`R1`) for `T_burn = 250` steps on `N = 1024`, clone exact state `x(250)` into two copies, keep running `R1` on Control, switch to `R2 = R1 + C` on Test (never overwriting `B`), and measure `Copy 2 − Copy 1` over `T_eval = 250` steps.
  - `m1_adj`: `B` at col `511`, `C` added at col `512`.
  - `d8_local`: `B` at `0, 8, 16, ...`, single `C` added at midpoint col `516`.
  - `d8_nested`: `B` at `0, 8, 16, ...`, `C` added at `4, 12, 20, ...` (exact binary-tree midpoint splitting).
- **Stage 3 (Quaternary `M2 → M3`):** Repeat branch-and-inject at `t = 500` adding `D` (col `513` for `m1_adj_d`, offset `2` for `d8_nested_d`) without overwriting `B` or `C`, comparing `Copy 2 − Copy 1` over `t = 500 → 750`.
- **Stage 4 (Async CRN Cascades):** Equalized effective sweeps (`α ∈ {0.2, 0.5, 0.8}`), common random numbers between Control and Test, separating `global_frozen`, `non_injected_frozen`, and `A_only_frozen`.

## Structure
```text
multiclass/
├── config.yaml
├── src/
│   ├── __init__.py
│   ├── rules.py             # Minimal ECAs & read-only robust tier loader
│   ├── metrics.py           # H1, H4/4, Δh, C_zlib, spread span/speed, KM/RMST
│   ├── engine.py            # Vectorized multi-rule sync & async CRN engine
│   ├── stage2_ternary.py    # 39 × 38 × 37 = 54,834 ordered cascades × 3 layouts
│   ├── stage3_quaternary.py # Gated Stage-2 cohort × 36 remaining D rules × 2 layouts
│   ├── stage4_async.py      # Equalized-horizon CRN async cascades (M2 & M3)
│   ├── analyze.py           # Summary tables, synergy/quenching/order analysis
│   └── visualize.py         # Figures, contact sheets, and ternary simplex maps
├── tests/
│   └── verify_cascade.py    # Exactness vs binary Mode 2, no-overwrite, clone & CRN checks
└── results/
    ├── stage2_ternary/
    ├── stage3_quaternary/
    ├── async/
    └── figures/
```

## Quick Commands (run from `Approach 2/`)
```powershell
python -m multiclass.tests.verify_cascade
python -m multiclass.src.stage2_ternary --workers 14
python -m multiclass.src.stage3_quaternary --workers 14
python -m multiclass.src.stage4_async --workers 14
python -m multiclass.src.analyze
python -m multiclass.src.visualize
```
