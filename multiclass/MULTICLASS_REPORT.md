# Multi-Class Sequential (Cascaded) Mixing of Robust Elementary Cellular Automata

Debaditya Das

## Overview

This isolated study extends the binary spatial mixing experiment (`Approach 2`) into **sequential multi-class (3-rule and 4-rule) cascades** without modifying any file outside `multiclass/`. Earlier non-infinite `N = 1024` runs are preserved in `results_n1024_archive/`; all primary results in `results/` satisfy the **exact infinite-lattice interior observation guarantee** (`margin = (N - W_obs) / 2 >= T_total` on both sides, enforced by `interior_obs_slice()` in `src/engine.py` and verified bit-for-bit against `N = 4096` in `tests/verify_cascade.py`).

### Exact Infinite-Lattice Sizing & Protocol
Every stage measures all macroscopic observables inside a strictly interior centered window **`W_obs = 256`** that never touches the lattice boundaries `0` or `N - 1` throughout the entire evolution `t = 0..T_total`:

| Stage | Horizon `T_total` | Required `N >= W_obs + 2*T_total` | Chosen `N` | Observed portion `W_obs` | Margin each side |
|---|---:|---:|---:|---|---:|
| Stage 2 (Ternary `M1 → M2`) | `500` (`250 + 250`) | `>= 1256` | **`1280`** | `[512 : 768]` (`256`) | **`512 >= 500`** |
| Stage 3 (Quaternary `M2 → M3`) | `750` (`250 + 250 + 250`) | `>= 1756` | **`1792`** | `[768 : 1024]` (`256`) | **`768 >= 750`** |
| Stage 4 (Async CRN `M2` & `M3`) | `500` eff. sweeps | `>= 1256` | **`2048`** | `[896 : 1152]` (`256`) | **`896 >= 500`** |

Spatially mixing rules `A` and `B` does not produce a single 8-bit ECA rule; the mixture `M1 = (A + B)` is defined exactly by its column rule map `R1`. Each stage branches from the evolved state into Control (`R_prev`) and Test (`R_next`, strictly protecting prior foreign rules from overwrite):
- **Stage 2 (`39 × 38 × 37 = 54,834` ordered cascades, `6` paired seeds):** `m1_adj` (`B@639, C@640`), `d8_local` (`B@0::8, C@644`), `d8_nested` (`B@0::8, C@4::8`). Pool: the `39` Mode-2 sync-robust rules (`convergent_25`: 8 Class I + 17 Class II; `active_11`: 11 Class II; `async_broken_3`: 3 Class II). Zero Class III/IV rules survived binary robustness.
- **Stage 3 (`300` gated `M2` triples × `36` remaining `D` rules, `8` paired seeds):** `m1_adj_d` (`B@895, C@896, D@897`) and `d8_nested_d` (`B@0::8, C@4::8, D@2::8`).
- **Stage 4 (`α ∈ {0.2, 0.5, 0.8}`, `H_burn = 250`, `H_eval = 250`, `10` seeds):** Common random numbers (CRN) between Control and Test on `240` ternary (`m1_adj`, `d8_nested`) and `80` quaternary (`m1_adj_d`, `d8_nested_d`) cascades.

## Key Findings

### 1. Stage 2 — Ternary Synchronous Cascades (`N = 1280`, `164,502` rows, `0` wraps)
| Layout | Non-trivial rows | Mean `M1 C_zlib` | Mean `M2 C_zlib` | Mean `ΔC_zlib` (nt) | Mean containment (nt) | Emergent | Quenched | Invaded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `m1_adj` | 37,410 | 0.0514 | 0.0522 | +0.0012 | 0.9991 | 2 | 14 | **118** |
| `d8_local` | 36,383 | 0.0598 | 0.0599 | +0.0002 | 0.9996 | 7 | 333 | **60** |
| `d8_nested` | 44,523 | 0.0598 | 0.0606 | +0.0011 | 0.8589 | **1,578** | **1,350** | — |

- **Synergistic collapse in `m1_adj` (all `118` cases on Rule `73`):** Unlike the earlier `N = 1024` run (`0` invasions), the exact infinite-lattice run reveals **`118` synergistic collapses** where base Rule `73` contained `B` alone (`1.00`) and `C` alone (`1.00`) in Mode 2 yet lost containment (`< 0.90`) when both sat side by side — led by `(73, 13, 1)` (`contained = 0.333`, `width_final = 19.0`) and `(73, 5, 1)` (`0.500`). *(Finite-sample variation with `S = 6` seeds on different-length initial rows may also contribute; `73` is the sole rule involved in both `m1_adj` and `d8_local` invasions.)*
- **All `60` `d8_local` invasions** also occur on borderline base **Rule `73`**.
- **Peak emergence & quenching in `d8_nested` (strictly interior `W_obs = 256`):**
  - Top emergent: **`73 → +32 (I) → +33 (II)`** explodes from `C_zlib = 0.378 → 0.895` (`+0.516`); max absolute `C_zlib` reaches **`0.905`**. **Rule `50`** repeatedly ignites `28 + B` mixtures (`~0.08–0.13 → 0.46–0.51`).
  - Top quenched: **`73 → +33 → +160 (I)`** freezes from **`0.556 → 0.089` (`−0.468`)**; **`73 → +33 → +23`** drops `0.556 → 0.090` (`−0.466`).

### 2. Ordering & Path-Order Hysteresis (`A → B → C` vs `A → C → B`)
- **`m1_adj` (chiral swap `[B, C]` vs `[C, B]`):** `0.00%` exceed `|ΔC_zlib| > 0.05` (`max = 0.047`), while **`0.31%`** shift containment by `> 0.20` (on borderline Rule `73`).
- **`d8_nested` (path-order hysteresis):** Even though the final rule maps are shift-equivalent, **`7.17%`** of non-trivial pairs differ by `|ΔC_zlib| > 0.05` (`max = 0.257`) and **`14.55%`** differ in containment by `> 0.20` purely due to **which foreign rule ran during `t = 0..250`** (including the `128 + 204 + B` erasure mechanism).

### 3. Stage 3 — Quaternary Cascades (`N = 1792`, `21,600` rows, `0` wraps)
Complexity **oscillates non-monotonically** when adding a 4th rule `D`:
- **`top_emergent` (`d8_nested_d`):** **`1,326 / 1,588` (`83.5%`) quenched** (mean `C_zlib: 0.450 → 0.220`). For example, `73 → +32 → +33` (`0.891`) collapses back to **`0.106–0.122` (`Δ = −0.784`)** under `29, 94, 156, 78`.
- **`top_quenched` (`d8_nested_d`):** **`27.4%` rebound to emergent**, led by **`73 → +33 → +19 → +160`** (`0.155 → 0.922`, **`+0.767`**) and **`73 → +33 → +51 → +104`** (`0.132 → 0.880`, **`+0.748`**).
- **`robust_survivor` (`d8_nested_d`):** Mostly stays ordered (`mean M2 = 0.054 → M3 = 0.060`), with `220 / 4,234` (`5.2%`) turning emergent.
- **`m1_adj_d` (`top_quenched`):** **`734 / 1,716`** invaded rows (`mean_contained_cond = 0.918`).

### 4. Stage 4 — Async CRN Cascades (`N = 2048`, `1,920` summary rows, `0` wraps)
- **Non-monotonic `α = 0.5` fragility minimum** persists on localized stacks (`m1_adj`: `0.909 → 0.873 → 0.908`; `m1_adj_d`: `0.982 → 0.969 → 0.982`).
- **Bulk periodic mixing reduces async containment sharply:** `d8_nested` drops to `0.454–0.470` (ternary) and `d8_nested_d` to **`0.215–0.223`** (quaternary), with global convergence `3.8%` at 4 rules.
- **Interior freezing separation (`d8_nested`, `α = 0.5`, `convergent_25`):** `34.4%` global vs `65.7%` non-`C` vs **`96.6%` `A`-only freezing**.

## Comparison Note vs Archived `N = 1024` Run
Core macroscopic phenomena (Rule `73` fragility, Rule `50` ignition on `28 + B`, `73 → +32 → +33` peak emergence and Stage-3 collapse, `73 → +33 → +19/+51` Stage-3 rebound, `d8_nested` path-order hysteresis, and the `α = 0.5` async CRN dip) reproduce cleanly across both runs. Moving to exact infinite-lattice margins (`N = 1280/1792/2048`, interior `W_obs = 256` everywhere) additionally revealed `118` `m1_adj` and `60` `d8_local` Rule-`73` invasions (up from `0` and `13`) and pushed the observed peak `C_zlib` up to `0.905` (ternary) and `0.922` (quaternary).

## Limitations
1. Restricted to the `39` Mode-2 sync-robust rules (Classes I and II only).
2. Stage 3 and Stage 4 evaluate deterministic stratified cohorts rather than the full `1.97M` 4-rule cascade space.
3. For `α`-asynchronous runs, `N = 2048` (`margin = 896 ≥ 500` effective sweeps) enforces interior isolation in expected-time units; rare long-tail stochastic chains exceeding `896` single-step propagations are checked via `wrapped_trials == 0` (all `0`).

## Outputs
- Verification: `tests/verify_cascade.py` (6/6 passed, including bit-for-bit `N = 1280` vs `N = 4096` proof)
- Tables: `results/analysis/` (`analysis_summary.json`, CSV tables) and `results/{stage2_ternary,stage3_quaternary,async}/*.parquet`
- Figures: `results/figures/` (`stage2_regimes_and_tiers.png`, `ordering_impact_ternary.png`, `ternary_contact_sheet.png`, `stage2_m1_vs_m2_zlib.png`, `stage3_quaternary_and_async.png`)
