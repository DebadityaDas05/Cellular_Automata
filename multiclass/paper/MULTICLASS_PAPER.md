# Synergistic Collapse, Path-Order Hysteresis, and Non-Monotonic Complexity Under Sequential Multi-Class Mixing of Robust Elementary Cellular Automata

Debaditya Das

## Abstract

Binary spatial mixing of Elementary Cellular Automata (ECAs) can both preserve ordered regimes and generate unexpected complexity through boundary frustration. Here we extend that framework to **sequential multi-class cascades**—injecting a third rule $C$ into the evolved pattern produced by $(A + B)$, and a fourth rule $D$ into $((A + B) + C)$—without collapsing heterogeneous rule maps into single 8-bit transition tables. Drawing from the canonical pool of 39 synchronously robust minimal representative ECAs identified in the prior binary study (8 Class I, 31 Class II; nested across 25 sync-and-async convergent, 11 active Class II, and 3 async-fragile Class II rules), we evaluate all $39 \times 38 \times 37 = 54{,}834$ ordered ternary cascades across three spatial geometries (164,502 configurations, 987,012 evolutions), a gated cohort of 300 ternary mixtures extended across all 36 remaining fourth rules (21,600 quaternary configurations), and equalized-horizon $\alpha$-asynchronous coupled-noise (CRN) cascades across $\alpha \in \{0.2, 0.5, 0.8\}$ (1,920 summary configurations, 19,200 paired runs). Every stage enforces exact infinite-lattice causal isolation by sizing periodic rings ($N = 1280$, $1792$, and $2048$ for Stages 2, 3, and 4 respectively) so that a centered interior observation window of width $W_{\text{obs}} = 256$ remains strictly decoupled from both lattice boundaries throughout the entire evolution.

We report four primary phenomena. First, **synergistic robustness collapse** occurs even under localized adjacent stacking: while every rule in the pool contained $B$ alone and $C$ alone in binary testing, placing $B$ and $C$ side by side (`m1_adj`) induces 118 containment failures—all on borderline base Rule 73, led by $(73, 13, 1)$ (containment $0.333$) and $(73, 5, 1)$ ($0.500$). Second, **nested periodic layering (`d8_nested`)** generates strong bidirectional complexity shifts (1,578 emergent and 1,350 quenched cascades; peak normalized compression $C_{\text{zlib}} = 0.905$), exemplified by $73 \to +32 \to +33$ ($0.378 \to 0.895$, $+0.516$) and $73 \to +33 \to +160$ ($0.556 \to 0.089$, $-0.468$), with Rule 50 recurring as a complexity igniter on $28 + B$ mixtures. Third, **path-order hysteresis** emerges despite shift-equivalent final rule maps: in `d8_nested`, 7.17% of non-trivial pairs differ by $|\Delta C_{\text{zlib}}| > 0.05$ (maximum $0.257$) and 14.55% differ in containment by more than $0.20$ solely due to which foreign rule evolved during the burn-in epoch ($t = 0$ to $250$), including an exact information-erasure mechanism for $128 + 204 + B$. Fourth, **complexity oscillates non-monotonically** upon adding a fourth rule $D$: 83.5% of previously emergent ternary mixtures quench (e.g., $73 \to +32 \to +33$: $0.891 \to 0.106$), while 27.4% of previously quenched mixtures rebound to emergent (e.g., $73 \to +33 \to +19 \to +160$: $0.155 \to 0.922$, $+0.767$). Under CRN asynchronous updating, the binary non-monotonic fragility minimum at $\alpha = 0.5$ persists across both ternary (`m1_adj`: $0.909 \to 0.873 \to 0.908$) and quaternary (`m1_adj_d`: $0.982 \to 0.969 \to 0.982$) stacks, while bulk periodic mixing drives global convergence down to $3.8\%$ at four rules.

**Keywords:** elementary cellular automata, multi-class mixing, sequential cascade, rule-map layering, infinite-lattice light cone, path-order hysteresis, synergistic collapse, asynchronous updating

---

## 1. Introduction

Spatially heterogeneous Elementary Cellular Automata (ECAs) assign distinct local Boolean transition functions to different lattice sites, introducing stationary interfaces between incompatible rules. Prior exhaustive binary studies across the 88 Wolfram minimal representative ECAs showed that pairing just two rules produces asymmetric robustness collapse, sparse-density peaks in emergent aperiodicity, quenching of chaotic/complex dynamics by ordered inclusions, and non-monotonic fragility under asynchronous updating.

When extending binary mixing to three or more rules, two fundamentally distinct experimental protocols exist:

1. **Simultaneous mixing**, in which rules $A, B, C, \dots$ are assigned together at $t = 0$ and evolve against random initial conditions.
2. **Sequential (cascaded) mixing**, in which a binary mixture $M_1 = (A + B)$ evolves first into its dynamical pattern, a third rule $C$ is then injected into that evolved mixture without overwriting $B$ to form $M_2 = (A + B) + C$, and a fourth rule $D$ is subsequently injected to form $M_3 = ((A + B) + C) + D$.

Because spatial mixing does **not** collapse distinct 8-bit ECA rules into a single uniform rule, propagating a mixed system requires retaining its exact spatial **rule map** $R = (r_0, r_1, \dots, r_{N-1})$ rather than attempting to approximate the mixture with a single Wolfram code. Every cell continues executing its own assigned rule; emergent behavior arises strictly from boundary coupling across neighboring columns.

Restricting the rule pool to the 39 synchronously robust ECAs surviving the prior binary Mode 2 study (all belonging to ordered Classes I and II; zero Class III or IV rules survived) isolates a particularly sharp research question: *can sequentially layering individually robust, ordered rules destabilize one another, ignite aperiodic complexity, exhibit history dependence, or fail under asynchronous noise?* Specifically, this paper addresses five questions:

1. Does stacking two individually contained foreign columns side by side trigger **synergistic robustness collapse** inside a previously robust base rule?
2. How do macroscopic complexity ($C_{\text{zlib}}$) and containment stratify across Wolfram class combinations (`I+I+I`, `I+I+II`, `I+II+II`, `II+II+II`) and prior binary robustness tiers?
3. Does the **order of sequential injection** ($A \to B \to C$ versus $A \to C \to B$) alter outcomes—both through spatial chirality and through dynamical **path-order hysteresis**?
4. When a fourth rule $D$ is injected into surviving, emergent, quenched, or order-sensitive ternary mixtures, does complexity accumulate monotonically or reverse?
5. How do asynchronous coupled-noise containment and freezing separation evolve from three rules to four rules across synchrony rates $\alpha \in \{0.2, 0.5, 0.8\}$?

---

## 2. Rule Pool and Exact Infinite-Lattice Methodology

### 2.1 Nested Robustness Tiers from the Binary Study

All multi-class cascades draw strictly from the 39 minimal representative ECAs passing the persistent single-column Mode 2 containment gate ($R_{\text{cont}} \ge 0.90$) in the preceding binary experiment. No binary experiments were re-run; prior Mode 2 tables are accessed read-only solely for tier tagging and binary-parent reference checks. Every rule carries one of three mutually exclusive tier labels derived from the prior binary asynchronous study (Table 1).

| Tier code | Tier label | Rules | Wolfram Class I | Wolfram Class II |
|---|---|---:|---|---|
| `C` | `convergent_25` (sync & async contained, base-frozen) | 25 | 0, 8, 32, 40, 128, 136, 160, 168 (8) | 4, 12, 13, 36, 44, 72, 76, 77, 78, 104, 132, 140, 164, 172, 200, 204, 232 (17) |
| `A` | `active_11` (sync & async contained, active base) | 11 | — (0) | 1, 5, 19, 28, 29, 50, 51, 73, 94, 108, 156 (11) |
| `B` | `async_broken_3` (sync robust, broke under async) | 3 | — (0) | 23, 33, 178 (3) |

Notably, Rule 73 (the most borderline Mode 2 survivor at binary $R_{\text{cont}} = 0.9336$) and Rule 29 (half of Mode 2's strongest emergent Class II+II pair, $29 + 164$) sit in `active_11`, while Rules 23, 33, and 178 form `async_broken_3`. Because zero Class III or Class IV rules survived binary Mode 1 or Mode 2 robustness, this study tests strictly multi-rule interactions among ordered Class I and Class II ECAs.

### 2.2 Rule-Map Representation and Branch-and-Inject Evolution

On a periodic one-dimensional ring of length $N$, a configuration $x(t) \in \{0, 1\}^N$ evolves synchronously via a column-indexed rule map $R \in \{0, \dots, 255\}^N$:

$$x_i(t+1) = f_{R_i}\!\bigl(x_{i-1}(t),\, x_i(t),\, x_{i+1}(t)\bigr),$$

where $f_r(l, c, s)$ indexes the 8-bit Wolfram lookup table of rule $r$ at position $4l + 2c + s$. Introducing a new foreign rule produces a new rule map by assigning that rule strictly to unoccupied (base-rule $A$) columns while raising an assertion error if any protected prior foreign column ($B$, or $B$ and $C$) would be overwritten.

At each sequential stage, the prior mixture evolves first for a burn-in duration $T_{\text{burn}}$ so that the incoming rule enters the settled dynamical pattern rather than random initial noise. The state is then cloned into two identical copies:

1. **Control copy:** continues evolving under the prior rule map ($R_1$ in Stage 2; $R_2$ in Stage 3) for evaluation horizon $T_{\text{eval}} = 250$.
2. **Test copy:** switches to the augmented rule map ($R_2 = R_1 + C$ in Stage 2; $R_3 = R_2 + D$ in Stage 3) over the identical evaluation horizon $T_{\text{eval}} = 250$.

Because every $(A, B, C)$ triple is seeded solely by the base rule $A$ (`SeedSequence([20261227, 200, A])`, initial density $\rho_0 = 0.5$), paired ordering comparisons between $A \to B \to C$ and $A \to C \to B$ start from bit-for-bit identical initial rows.

### 2.3 Exact Infinite-Lattice Interior Observation Guarantee

Because ECA neighborhoods have radius $r = 1$, causal information travels at most one site per synchronous step. Over a full multi-stage history of total duration $T_{\text{total}}$, a centered interior observation window of width $W_{\text{obs}}$ is mathematically identical to an infinite lattice $\mathbb{Z}$ (zero causal contact with boundaries $0$ or $N - 1$) if and only if both margins satisfy

$$\frac{N - W_{\text{obs}}}{2} \ge T_{\text{total}} \iff N \ge W_{\text{obs}} + 2 T_{\text{total}}.$$

Every stage enforces this inequality automatically via an explicit runtime assertion (`interior_obs_slice()`) and uses a constant interior observation width $W_{\text{obs}} = 256$ across **all** layouts (including periodic nested layering), ensuring both zero boundary contact and exact byte-for-byte comparability of Deflate compression ratios $C_{\text{zlib}}$ across every stage and layout (Table 2).

| Stage | Horizon $T_{\text{total}}$ | Minimum $N$ | Chosen $N$ | Observed window `[start:stop]` | Margin each side |
|---|---:|---:|---:|---|---:|
| Stage 2 (Ternary `M1 → M2`) | 500 ($250 + 250$) | $\ge 1256$ | **1280** | `[512 : 768]` ($W_{\text{obs}} = 256$) | **512** ($\ge 500$) |
| Stage 3 (Quaternary `M2 → M3`) | 750 ($250 + 250 + 250$) | $\ge 1756$ | **1792** | `[768 : 1024]` ($W_{\text{obs}} = 256$) | **768** ($\ge 750$) |
| Stage 4 (Async CRN `M2` & `M3`) | 500 eff. sweeps | $\ge 1256$ | **2048** | `[896 : 1152]` ($W_{\text{obs}} = 256$) | **896** ($\ge 500$) |

All chosen values of $N$ are exact multiples of $8$, preserving seam-free alignment for all periodic $d = 8$ nested midpoint layouts. An automated verification test (`tests/verify_cascade.py`) embeds the identical backward light cone of `[512 : 768]` inside both $N = 1280$ and $N = 4096$ with unrelated random states outside the cone and confirms **bit-for-bit equality** after all $500$ steps. For $\alpha$-asynchronous runs, $N = 2048$ guarantees interior isolation in expected-time (effective-sweep) units, supplemented by explicit periodic wrap checks across all runs (0 wraps observed).

### 2.4 Spatial Layouts and Experimental Stages

1. **Stage 2 — Exhaustive Ternary Cascades ($39 \times 38 \times 37 = 54{,}834$ ordered triples, $S = 6$ seeds, $N = 1280$):**
    - `m1_adj` (localized stacking): $R_1$ places $B$ at column $639$; $R_2$ inserts $C$ at adjacent column $640$ ($B$ untouched).
    - `d8_local` (single intruder in periodic mix): $R_1$ places $B$ at $0, 8, 16, \dots$ ($12.5\%$ $B$, $87.5\%$ $A$); $R_2$ inserts one persistent column of $C$ at midpoint column $644$.
    - `d8_nested` (binary-tree midpoint layering): $R_1$ places $B$ at $0, 8, 16, \dots$; $R_2$ inserts periodic $C$ at $4, 12, 20, \dots$ ($12.5\%$ $B$, $12.5\%$ $C$, $75.0\%$ $A$).
2. **Stage 3 — Gated Quaternary Cascades ($300$ $M_2$ triples $\times$ $36$ remaining $D$ rules, $S = 8$ seeds, $N = 1792$):**
   A deterministic cohort is selected from Stage 2: `robust_survivor` (150 triples stratified across class and tier combinations passing containment in both `m1_adj` and `d8_nested`), `top_emergent` (50 largest $\Delta C_{\text{zlib}} > 0$ in `d8_nested`), `top_quenched` (50 most negative $\Delta C_{\text{zlib}} < 0$ in `d8_nested`), and `top_order_sensitive` (50 largest ordering gap between $(A, B, C)$ and $(A, C, B)$ on `m1_adj`). Each is evolved through $t = 0 \to 250$ ($R_1$) and $t = 250 \to 500$ ($R_2$), then branched over $t = 500 \to 750$ across:
    - `m1_adj_d`: $B@895, C@896, D@897$.
    - `d8_nested_d`: $B@0::8, C@4::8, D@2::8$ ($12.5\%$ $B$, $12.5\%$ $C$, $12.5\%$ $D$, $62.5\%$ $A$).
3. **Stage 4 — Equalized-Horizon Asynchronous CRN Cascades ($\alpha \in \{0.2, 0.5, 0.8\}$, $H_{\text{burn}} = 250$, $H_{\text{eval}} = 250$, $S = 10$ seeds, $N = 2048$):**
   Evaluates 240 stratified ternary cascades (`m1_adj`, `d8_nested`: 40 emergent, 40 quenched, 70 `convergent_25`, 50 `active_11`, 40 `async_broken_3`) and 80 stratified quaternary cascades (`m1_adj_d`, `d8_nested_d`: 20 emergent, 20 quenched, 25 robust, 15 invaded). Control and Test share identical random update masks at every clock step (**common random numbers**, CRN), and maximum clock steps scale as $t_{\max} = \text{round}(H / \alpha)$ to equalize expected updates per site.

### 2.5 Observables and Regime Criteria

Steady-state macroscopic observables—density $\rho$, normalized spatial block entropy $h_4 = H_4/4$, entropy rate $\Delta h = H_4 - H_3$, activity $a$, and Deflate level-1 compression ratio $C_{\text{zlib}}$—are averaged over the final $W_t = 50$ synchronous steps ($40$ clock steps async) strictly inside the interior window $W_{\text{obs}} = 256$.

Microscopic disruption is measured conditionally on **non-trivial trials** (those where Test ever differs from Control during $T_{\text{eval}}$) via circularly unwrapped span width $w(T_{\text{eval}})$, effective spread speed

$$v = \max\!\left(0,\; \frac{w(T_{\text{eval}}) - 1}{2(T_{\text{eval}} - 1)}\right),$$

full-cone Hamming distance $d_{\text{cone}}$, and interior non-injected Hamming distance $d_{\text{non-inj}}$ (excluding columns of the newly added rule $C$ or $D$). Localized trials are classified as **contained** if $w \le 13$ or $v \le 0.05$, and **healed** if $w = 0$. Across all layouts, $\Delta C_{\text{zlib}} > +0.05$ flags `emergent_complex` and $\Delta C_{\text{zlib}} < -0.05$ flags `order_induced`; remaining `d8_nested` cascades are labeled `robust_unchanged` when $|\Delta C_{\text{zlib}}| \le 0.05$, $|\Delta h_4| \le 0.05$, and $d_{\text{non-inj}} \le 0.08$, else `intermediate_shift`. For localized stacks, a triple exhibits **synergistic collapse** on `m1_adj` when both binary Mode 2 pairs $(A, B)$ and $(A, C)$ achieved containment $\ge 0.90$ yet the stacked cascade drops below $0.90$.

In Stage 4, three distinct freezing fractions are recorded inside $W_{\text{obs}} = 256$: `global_frozen` (no unstable site anywhere in $W_{\text{obs}}$), `non_inj_frozen` (no unstable site excluding the newly injected rule), and `a_only_frozen` (no unstable site among original base-rule $A$ columns).

---

## 3. Experimental Results

### 3.1 Verification and Execution Summary

All six automated checks in `tests/verify_cascade.py` passed prior to running the full pipeline: (i) exact tier loading (`25 / 11 / 3`), (ii) bit-for-bit parity with the prior binary Mode 2 step function, (iii) exact equivalence between the batched multi-$C$ kernel and single-pair branching, (iv) strict no-overwrite protection for prior foreign columns, (v) zero noise divergence under CRN null injection plus circular wrap handling, and (vi) bit-for-bit equality between $N = 1280$ (`[512 : 768]`) and $N = 4096$ (`[1920 : 2176]`) after $T_{\text{total}} = 500$ steps. Across all three experimental stages, **0 periodic boundary wraps** occurred. Total runtime on 14 CPU workers was 1,144s (Stage 2), 330s (Stage 3), and 489s (Stage 4), producing compact Parquet summaries totaling 5.19 MB.

### 3.2 Stage 2: Ternary Sequential Cascades (`N = 1280`, `164,502` rows)

Table 3 summarizes regime distributions and conditional containment across all 54,834 ordered cascades per layout.

| Layout | Non-trivial rows | Mean $M_1$ $C_{\text{zlib}}$ | Mean $M_2$ $C_{\text{zlib}}$ | Mean $\Delta C_{\text{zlib}}$ (nt) | Mean cont. (nt) | Emergent | Quenched | Invaded | Unchanged / Contained / Healed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `m1_adj` (`B@639, C@640`) | 37,410 | 0.0514 | 0.0522 | +0.0012 | 0.9991 | 2 | 14 | **118** | 33,993 cont. / 3,283 healed |
| `d8_local` (`B@0::8, C@644`) | 36,383 | 0.0598 | 0.0599 | +0.0002 | 0.9996 | 7 | 333 | **60** | 32,450 cont. / 3,533 healed |
| `d8_nested` (`B@0::8, C@4::8`) | 44,523 | 0.0598 | 0.0606 | +0.0011 | 0.8589 | **1,578** | **1,350** | — | 25,531 unch. / 16,064 shift |

#### Synergistic Robustness Collapse (`m1_adj` and `d8_local`)
Every single one of the **118 `m1_adj` invasions** (0.32% of non-trivial cascades) and **60 `d8_local` invasions** occurs on base **Rule 73**. No other rule in the 39-rule pool ever failed localized containment under ternary stacking. Table 4 lists the most severe synergistic collapses where both Mode 2 binary parents $(73, B)$ and $(73, C)$ stayed at or above $0.90$ containment individually yet failed when combined side by side.

| Base $A$ | First $B$ | Second $C$ | Class combo | Binary `AB` cont. | Binary `AC` cont. | Stacked `m1_adj` cont. | Final width $w$ | Spread speed $v$ |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 73 | 13 | 1 | `II+II+II` | 1.000 | 1.000 | **0.333** | 19.0 | 0.0361 |
| 73 | 5 | 1 | `II+II+II` | 1.000 | 1.000 | **0.500** | 14.8 | 0.0276 |
| 73 | 13 | 78 | `II+II+II` | 1.000 | 0.909 | **0.500** | 17.0 | 0.0331 |
| 73 | 13 | 77 | `II+II+II` | 1.000 | 1.000 | **0.500** | 18.5 | 0.0351 |
| 73 | 13 | 140 | `II+II+II` | 1.000 | 0.923 | **0.500** | 16.0 | 0.0311 |
| 73 | 13 | 136 | `I+II+II` | 1.000 | 0.923 | **0.500** | 16.0 | 0.0311 |
| 73 | 13 | 200 | `II+II+II` | 1.000 | 0.909 | **0.500** | 16.0 | 0.0311 |
| 73 | 1 | 5 | `II+II+II` | 1.000 | 1.000 | **0.600** | 13.2 | 0.0245 |

Zero buffered rescues were observed on `m1_adj` because all 39 rules already passed binary containment at $R_{\text{cont}} \ge 0.90$.

#### Stratification by Wolfram Class and Binary Tier (`d8_nested`)
Table 5 reports how emergent complexity, quenching, and containment vary across Wolfram class combinations and nested robustness tiers on `d8_nested`.

| Stratum | Triples | Non-trivial | Mean $M_1 C_{\text{zlib}}$ | Mean $M_2 C_{\text{zlib}}$ | Mean cont. (nt) | Emergent (%) | Quenched (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Class `I+I+I` | 336 | 0 | 0.017 | 0.017 | — | 0.00 | 0.00 |
| Class `I+I+II` | 5,208 | 2,565 | 0.045 | 0.044 | 0.887 | 1.19 | 1.27 |
| Class `I+II+II` | 22,320 | 17,356 | 0.060 | 0.060 | 0.864 | 2.47 | 2.62 |
| Class `II+II+II` | 26,970 | 24,602 | 0.063 | 0.065 | 0.852 | **3.57** | 2.60 |
| Tier `C+C+C` (`convergent_25`) | 13,800 | 8,426 | 0.037 | 0.038 | **0.986** | 0.46 | 0.00 |
| Tier `A+C+C` | 19,800 | 16,598 | 0.060 | 0.061 | 0.859 | 2.16 | 2.85 |
| Tier `A+A+C` | 8,250 | 7,821 | 0.080 | 0.079 | 0.771 | 4.13 | 5.59 |
| Tier `A+A+A` (`active_11`) | 990 | 949 | 0.095 | 0.094 | 0.692 | 6.06 | **6.16** |
| Tier `A+B+C` | 4,950 | 4,586 | 0.078 | 0.080 | 0.794 | 8.08 | 3.76 |
| Tier `A+A+B` | 990 | 904 | 0.098 | 0.102 | **0.676** | 11.72 | 5.45 |
| Tier `A+B+B` | 198 | 183 | 0.091 | 0.102 | 0.734 | 15.15 | 3.03 |
| Tier `B+B+B` (`async_broken_3`) | 6 | 6 | 0.075 | 0.089 | 0.778 | **16.67** | 0.00 |

Whereas pure `convergent_25` cascades (`C+C+C`) remain 98.6% contained with only 0.46% emergence and 0.00% quenching, every step toward active (`A`) or async-fragile (`B`) rules increases emergence sharply, peaking at 15.15% (`A+B+B`) and 16.67% (`B+B+B`).

#### Strongest Bidirectional Shifts in `d8_nested`
Table 6 lists the strongest emergent and quenched ternary cascades measured strictly inside `[512 : 768]`. The highest absolute compressibility reached across Stage 2 is **$C_{\text{zlib}} = 0.905$**.

| Direction | $A \to B \to C$ | Class combo | $M_1$ $C_{\text{zlib}}$ | $M_2$ $C_{\text{zlib}}$ | $\Delta C_{\text{zlib}}$ | $M_2$ $h_4$ | $M_2$ $\Delta h$ |
|---|---|---|---:|---:|---:|---:|---:|
| Emergent | $73 \to 32 \to 33$ | `I+II+II` | 0.378 | **0.895** | **+0.516** | 0.966 | 0.958 |
| Emergent | $28 \to 232 \to 50$ | `II+II+II` | 0.076 | 0.473 | +0.397 | 0.956 | 0.933 |
| Emergent | $28 \to 178 \to 50$ | `II+II+II` | 0.109 | 0.490 | +0.381 | 0.943 | 0.916 |
| Emergent | $73 \to 160 \to 51$ | `I+II+II` | 0.319 | 0.698 | +0.379 | 0.984 | 0.969 |
| Emergent | $28 \to 23 \to 50$ | `II+II+II` | 0.083 | 0.461 | +0.378 | 0.913 | 0.880 |
| Emergent | $28 \to 164 \to 50$ | `II+II+II` | 0.091 | 0.467 | +0.377 | 0.941 | 0.923 |
| Emergent | $28 \to 33 \to 50$ | `II+II+II` | 0.131 | 0.507 | +0.376 | 0.942 | 0.904 |
| Quenched | $73 \to 33 \to 160$ | `I+II+II` | 0.556 | **0.089** | **−0.468** | 0.915 | 0.690 |
| Quenched | $73 \to 33 \to 23$ | `II+II+II` | 0.556 | 0.090 | −0.466 | 0.899 | 0.783 |
| Quenched | $73 \to 1 \to 23$ | `II+II+II` | 0.542 | 0.089 | −0.453 | 0.893 | 0.733 |
| Quenched | $73 \to 1 \to 51$ | `II+II+II` | 0.542 | 0.096 | −0.446 | 0.905 | 0.742 |
| Quenched | $73 \to 33 \to 168$ | `I+II+II` | 0.556 | 0.129 | −0.428 | 0.972 | 0.934 |
| Quenched | $73 \to 1 \to 19$ | `II+II+II` | 0.542 | 0.120 | −0.422 | 0.899 | 0.737 |
| Quenched | $73 \to 33 \to 0$ | `I+II+II` | 0.556 | 0.134 | −0.422 | 0.882 | 0.746 |

Two striking structural motifs stand out: **Rule 50** acts as a recurring complexity igniter across nearly every $28 + B$ mixture (raising $C_{\text{zlib}}$ from $0.08\text{–}0.13$ to $0.46\text{–}0.51$), while Class I rules **0, 160, and 168** can quench the active $(73 + 33)$ mixture from $0.556$ down to $0.089\text{–}0.134$.

![Stage 2 regime breakdown by layout, Wolfram class mix shifts, and base-rule tier stability](../results/figures/stage2_regimes_and_tiers.png)

![Paired M1 control versus M2 injected normalized compression ratios inside the interior observation window](../results/figures/stage2_m1_vs_m2_zlib.png)

![Spacetime diagrams inside the interior window [512:767] of N=1280 for top emergent, top quenched, synergistic collapse, and chiral ordering cases](../results/figures/ternary_contact_sheet.png)

### 3.3 Ordering Asymmetry and Path-Order Hysteresis

Comparing every unordered pair $\{B, C\}$ in reverse order ($A \to B \to C$ versus $A \to C \to B$; 27,417 unordered comparisons per layout) separates **spatial chirality** from **dynamical path-order hysteresis**:

- **Localized chirality (`m1_adj`, 23,098 non-trivial comparisons):** Mean $|\Delta C_{\text{zlib}}| = 0.0020$, maximum $0.0471$, with **0.00%** exceeding $0.05$. However, **0.31%** shift containment by more than $0.20$ on borderline Rule 73 pairs.
- **Path-order hysteresis (`d8_nested`, 24,854 non-trivial comparisons):** Although the final rule maps $R_2(A, B, C)$ and $R_2(A, C, B)$ are shift-equivalent (swapping offsets $0::8$ and $4::8$), **7.17%** of pairs differ by $|\Delta C_{\text{zlib}}| > 0.05$ (**4.71%** by $> 0.10$; maximum **$0.257$**), and **14.55%** shift containment by more than $0.20$ (Table 7).

| Base $A$ | Pair $\{B, C\}$ | $A \to B \to C$ $C_{\text{zlib}}$ (cont.) | $A \to C \to B$ $C_{\text{zlib}}$ (cont.) | $|\Delta C_{\text{zlib}}|$ | $|\Delta \text{cont.}|$ |
|---:|---|---:|---:|---:|---:|
| 73 | $\{50, 72\}$ | 0.482 (0.833) | 0.225 (0.000) | **0.257** | **0.833** |
| 73 | $\{33, 72\}$ | 0.388 (0.000) | 0.158 (0.000) | 0.229 | 0.000 |
| 73 | $\{29, 50\}$ | 0.221 (0.000) | 0.448 (0.000) | 0.227 | 0.000 |
| 94 | $\{33, 36\}$ | 0.376 (0.000) | 0.161 (0.000) | 0.215 | 0.000 |
| 94 | $\{33, 44\}$ | 0.434 (0.500) | 0.222 (0.000) | 0.212 | 0.500 |
| 73 | $\{33, 76\}$ | 0.401 (0.000) | 0.190 (0.000) | 0.211 | 0.000 |
| 73 | $\{72, 77\}$ | 0.313 (1.000) | 0.112 (0.000) | 0.201 | **1.000** |
| 73 | $\{77, 200\}$ | 0.100 (0.000) | 0.297 (1.000) | 0.198 | **1.000** |
| 8 | $\{1, 5\}$ | 0.219 (1.000) | 0.031 (1.000) | 0.188 | 0.000 |

In addition to complex Class II hysteresis—including complete containment flips from $1.000$ to $0.000$ on $(73, 72, 77)$ and $(73, 77, 200)$—the scatter plot exhibits a sharp rectangular boundary near $0.22$ caused by an **information-erasure mechanism**: when Class I rules (such as 8 or 128) run first alongside a non-preserving partner $B$, the lattice collapses to all zeros before identity Rule 204 or Rule 1 arrives ($C_{\text{zlib}} \approx 0.008\text{–}0.031$). When the preserving rule arrives *first*, it traps nonzero sites that survive the burn-in epoch and sustain permanent periodic structures ($C_{\text{zlib}} \approx 0.219\text{–}0.225$).

![Comparison of chiral ordering on m1_adj and path-order hysteresis on d8_nested](../results/figures/ordering_impact_ternary.png)

### 3.4 Stage 3: Quaternary Sequential Cascades (`N = 1792`, `21,600` rows)

Adding a fourth rule $D$ reveals striking **non-monotonic reversal** of Stage 2 extremes (Table 8).

| Layout & Stage-2 cohort | Rows | Non-trivial | Mean $M_2$ $C_{\text{zlib}}$ | Mean $M_3$ $C_{\text{zlib}}$ | Mean $\Delta C_{\text{zlib}}$ (nt) | Mean cont. (nt) | Emergent (+D) | Quenched (+D) | Invaded (+D) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `d8_nested_d` / `robust_survivor` | 5,400 | 4,234 | 0.054 | 0.060 | +0.0067 | 0.691 | 220 (5.2%) | 59 (1.4%) | — |
| `d8_nested_d` / `top_emergent` | 1,800 | 1,588 | 0.450 | **0.220** | **−0.2606** | 0.192 | 46 (2.9%) | **1,326 (83.5%)** | — |
| `d8_nested_d` / `top_quenched` | 1,800 | 1,794 | 0.124 | 0.163 | +0.0385 | 0.243 | **492 (27.4%)** | 217 (12.1%) | — |
| `d8_nested_d` / `top_order_sensitive` | 1,800 | 1,796 | 0.291 | 0.191 | −0.1006 | 0.220 | 201 (11.2%) | 1,136 (63.3%) | — |
| `m1_adj_d` / `robust_survivor` | 5,400 | 3,763 | 0.045 | 0.046 | +0.0020 | **1.000** | 8 | 0 | 0 |
| `m1_adj_d` / `top_emergent` | 1,800 | 1,500 | 0.118 | 0.118 | −0.0011 | 0.978 | 0 | 0 | 125 |
| `m1_adj_d` / `top_quenched` | 1,800 | 1,716 | 0.441 | 0.439 | −0.0026 | 0.918 | 0 | 0 | **734** |
| `m1_adj_d` / `top_order_sensitive` | 1,800 | 1,753 | 0.435 | 0.436 | +0.0007 | 0.915 | 0 | 0 | **821** |

- **Collapse of emergent ternary mixtures:** **83.5%** of `top_emergent` triples collapse upon adding $D$ in `d8_nested_d`. The peak Stage 2 cascade $73 \to 32 \to 33$ ($0.891$) drops back to **$0.106\text{–}0.122$** ($\Delta C_{\text{zlib}} = -0.784$) when followed by Rule 29, 94, 156, or 78.
- **Rebound of quenched ternary mixtures:** **27.4%** of `top_quenched` triples rebound back into high complexity, achieving the highest compression ratios recorded across the entire study:
    - $73 \to 33 \to 19 \to 160$: $0.155 \to$ **$0.922$** ($\Delta = \mathbf{+0.767}$, $h_4 = 0.979$, $\Delta h = 0.970$)
    - $73 \to 33 \to 51 \to 104$: $0.132 \to$ **$0.880$** ($\Delta = \mathbf{+0.748}$, $h_4 = 0.973$)
    - $73 \to 33 \to 51 \to 40$: $0.132 \to 0.866$ ($\Delta = +0.734$)
    - $73 \to 33 \to 51 \to 168$: $0.132 \to 0.862$ ($\Delta = +0.730$)
- **Localized stacking at four rules (`m1_adj_d`):** The `robust_survivor` cohort stays **100.0%** contained across 3,763 non-trivial cascades, whereas adding $D$ adjacent to $[B, C]$ in the `top_quenched` and `top_order_sensitive` cohorts produces 734 and 821 invasions respectively (all concentrated on Rule 73 / active mixtures).

### 3.5 Stage 4: Asynchronous CRN Cascades (`N = 2048`, `1,920` summary rows)

Table 9 summarizes coupled-noise asynchronous containment and interior freezing separation across synchrony rates $\alpha \in \{0.2, 0.5, 0.8\}$.

| Stage / Layout | $\alpha$ | Control conv. | Test conv. | $\Delta$ conv. | Global frozen | Non-inj. frozen | $A$-only frozen | CRN cont. (nt) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ternary `m1_adj` ($n = 240$) | 0.2 | 0.274 | 0.209 | −0.065 | 0.213 | 0.273 | 0.334 | **0.909** |
| Ternary `m1_adj` ($n = 240$) | 0.5 | 0.280 | 0.214 | −0.066 | 0.214 | 0.273 | 0.328 | **0.873** |
| Ternary `m1_adj` ($n = 240$) | 0.8 | 0.268 | 0.205 | −0.063 | 0.205 | 0.262 | 0.320 | **0.908** |
| Ternary `d8_nested` ($n = 240$) | 0.2 | 0.274 | 0.186 | −0.088 | 0.193 | 0.290 | 0.407 | 0.454 |
| Ternary `d8_nested` ($n = 240$) | 0.5 | 0.275 | 0.183 | −0.092 | 0.191 | 0.289 | 0.407 | 0.461 |
| Ternary `d8_nested` ($n = 240$) | 0.8 | 0.226 | 0.170 | −0.055 | 0.175 | 0.272 | 0.391 | 0.470 |
| Quaternary `m1_adj_d` ($n = 80$) | 0.2 | 0.055 | 0.045 | −0.010 | 0.045 | 0.053 | 0.063 | **0.982** |
| Quaternary `m1_adj_d` ($n = 80$) | 0.5 | 0.055 | 0.044 | −0.011 | 0.044 | 0.055 | 0.063 | **0.969** |
| Quaternary `m1_adj_d` ($n = 80$) | 0.8 | 0.059 | 0.042 | −0.016 | 0.042 | 0.059 | 0.063 | **0.982** |
| Quaternary `d8_nested_d` ($n = 80$) | 0.2 | 0.050 | 0.038 | −0.013 | 0.040 | 0.053 | 0.259 | 0.223 |
| Quaternary `d8_nested_d` ($n = 80$) | 0.5 | 0.050 | 0.038 | −0.013 | 0.039 | 0.051 | 0.255 | 0.219 |
| Quaternary `d8_nested_d` ($n = 80$) | 0.8 | 0.050 | 0.038 | −0.013 | 0.044 | 0.056 | 0.260 | 0.215 |

Three findings mirror and extend the binary asynchronous results:

1. **Persistence of the intermediate-$\alpha$ fragility minimum:** Both ternary (`m1_adj`: $0.909 \to 0.873 \to 0.908$) and quaternary (`m1_adj_d`: $0.982 \to 0.969 \to 0.982$) localized stacks dip at $\alpha = 0.5$, driven primarily by `async_broken_3` bases (ternary `m1_adj` containment drops from $0.538$ at $\alpha = 0.2$ to **$0.306$** at $\alpha = 0.5$, rebounding to $0.485$ at $\alpha = 0.8$).
2. **Sharp drop in bulk periodic containment:** As periodic inclusions accumulate from 3 to 4 rules, mean CRN containment falls from $0.454\text{–}0.470$ (`d8_nested`) to **$0.215\text{–}0.223$** (`d8_nested_d`), with global convergence declining to $3.8\%$.
3. **Critical separation of base-only freezing:** On `d8_nested` at $\alpha = 0.5$, `convergent_25` cascades appear only 34.4% globally frozen (`test_conv = 0.337`)—yet non-$C$ sites are 65.7% frozen and original base-rule $A$ sites are **96.7% frozen**. Even in `quaternary / d8_nested_d / quenched_q`, global and non-$D$ freezing are $0.0\%$ while original $A$ columns freeze **70.0%** of the time.

![Stage 3 quaternary regime reversals, Stage 4 CRN containment across alpha, and interior freezing separation](../results/figures/stage3_quaternary_and_async.png)

---

## 4. Discussion

### 4.1 Why Infinite-Lattice Sizing Mattered
Enforcing $(N - W_{\text{obs}})/2 \ge T_{\text{total}}$ across the full multi-stage history rather than only during the final branch exposed an important methodological point. An earlier exploratory pass using $N = 1024$ (archived separately) reproduced the same macroscopic motifs—Rule 73 fragility, Rule 50 ignition, peak $73 \to 32 \to 33$ emergence followed by Stage 3 collapse, $73 \to 33 \to 19/51$ rebound, path-order hysteresis, and the $\alpha = 0.5$ CRN dip—but reported 0 `m1_adj` invasions and only 13 `d8_local` invasions. Sizing the rings strictly to $N = 1280$, $1792$, and $2048$ with interior $W_{\text{obs}} = 256$ revealed 118 `m1_adj` synergistic collapses and 60 `d8_local` invasions (all on Rule 73) and pushed peak observed $C_{\text{zlib}}$ from $0.866$ to $0.905$ (ternary) and from $0.853$ to $0.922$ (quaternary). While independent row realizations at $S = 6$ seeds contribute modest finite-sample variance, guaranteeing zero causal contact with periodic boundaries eliminates an avoidable confounder in multi-stage CA studies.

### 4.2 Mechanism of Non-Monotonic Complexity Oscillation
In one-dimensional nested periodic layering (`d8_nested` $\to$ `d8_nested_d`), each added foreign rule bisects the remaining base-rule $A$ intervals: spacing drops from $8$ (`M1`: 12.5% foreign) to $4$ (`M2`: 25.0% foreign) to $2$ (`M3`: 37.5% foreign, leaving 62.5% $A$). Rather than pushing the lattice monotonically toward disorder, each bisection changes the **spatial wavelength of boundary frustration**. When a newly inserted rule matches or blocks the phase of propagating defects emitted by earlier rules, high-complexity turbulence ($C_{\text{zlib}} \approx 0.89$) locks rapidly into vertical stripes ($C_{\text{zlib}} \approx 0.11$); conversely, inserting an incompatible phase divider into a locked ternary state shatters it back into near-incompressible dynamics ($C_{\text{zlib}} \approx 0.92$). This directly generalizes the binary Mode 2 observation that sparse periodic inclusions ($d = 32$) maximize emergent complexity more strongly than dense alternating mixtures ($d = 2$).

### 4.3 Hysteresis as an Emergent Consequence of Sequential Mixing
In spatial rule mixing, history matters even when the final rule map is identical up to spatial translation. Because every sequential stage injects a new rule into the **already evolved state** of the previous stage, transient attractors reached during burn-in constrain what subsequent rules can see. At the simplest extreme, Class I rules irreversibly erase state information before an identity or memory rule arrives; among Class II rules, the order of introduction between Rules 50, 72, 77, and 200 flips both macroscopic compressibility (by up to $0.257$) and complete spatial containment (from $1.000$ to $0.000$).

### 4.4 Practical Implications for Multi-Rule Robustness
Three conclusions generalize cleanly beyond binary mixing: (i) **binary robustness does not guarantee multi-rule stability**, even against adjacent defects (Rule 73); (ii) **tier inheritance is strongly predictive**, with `convergent_25`-only cascades maintaining 98.6% sync containment and 96.7% $A$-only async freezing; and (iii) **measuring only global fixed points drastically underestimates base-layer stability** in multi-rule mixtures, because persistent oscillations on minority foreign columns mask complete freezing of the original base substrate.

---

## 5. Limitations

1. **Class I and II restriction:** Because zero Class III or Class IV ECAs passed binary Mode 2 robustness, all cascades here combine Class I and Class II rules; cross-mixing robust bases with chaotic Class III or complex Class IV rules remains an important follow-up.
2. **Sample sizes and gated cohorts:** Stage 2 uses $S = 6$ seeds per ordered triple across all 54,834 cascades (so borderline Rule 73 estimates carry finite-sample uncertainty that warrants high-seed verification, e.g., $S = 30$). Stages 3 and 4 evaluate deterministic stratified cohorts rather than all $1{,}974{,}024$ four-rule cascades.
3. **Asymptotic horizons and stochastic tails:** Burn-in and evaluation windows are fixed at 250 steps (sync) or 250 effective sweeps (async); longer horizons could shift borderline hysteresis boundaries. Under $\alpha$-asynchronous updating, $N = 2048$ ensures interior isolation in expected-time units, verified empirically via zero periodic wrap events.
4. **Chaos versus computation:** Normalized compression ratio $C_{\text{zlib}}$ and block entropy $h_4$ separate ordered, periodic, and aperiodic dynamics reliably but do not distinguish Class III chaos from Class IV glider-based computation.

---

## 6. Conclusion

Sequential multi-class mixing of individually robust Class I and Class II Elementary Cellular Automata produces rich, non-additive behavior that cannot be inferred from binary tests alone. Under exact infinite-lattice interior observation ($N = 1280$, $1792$, $2048$; $W_{\text{obs}} = 256$; zero boundary wraps), stacking two individually contained defects reveals 118 synergistic collapses on borderline Rule 73, nested periodic layering produces up to $C_{\text{zlib}} = 0.905$ (ternary) and $0.922$ (quaternary) alongside sharp quenching, and addition order generates pronounced path-order hysteresis in 7.17% of shift-equivalent ternary pairs. Extending cascades from three to four rules reverses complexity non-monotonically—quenching 83.5% of previously emergent mixtures while rebounding 27.4% of previously quenched ones. Under coupled-noise asynchronous updating, intermediate-synchrony fragility ($\alpha = 0.5$) persists across both ternary and quaternary stacks, while separating original base-rule freezing from global freezing remains essential for interpreting multi-rule stability.

---

## Appendix: Reproducibility and Artifacts

All code, configuration, verification tests, figures, and summary datasets reside strictly inside `multiclass/` (zero edits to prior `Approach 2/` files):

- **Configuration:** `multiclass/config.yaml` (`seed_root: 20261227`)
- **Core engine & tests:** `multiclass/src/engine.py`, `multiclass/src/rules.py`, `multiclass/src/metrics.py`, `multiclass/tests/verify_cascade.py`
- **Pipeline scripts:** `stage2_ternary.py`, `stage3_quaternary.py`, `stage4_async.py`, `analyze.py`, `visualize.py`
- **Compact datasets:** `multiclass/results/stage2_ternary/ternary_cascade_summary.parquet` (4.34 MB), `multiclass/results/stage3_quaternary/quaternary_cascade_summary.parquet` (0.79 MB), `multiclass/results/async/async_cascade_summary.parquet` (0.06 MB)
- **Analysis tables & manifests:** `multiclass/results/analysis/analysis_summary.json` and companion CSV tables; stage manifests with exact seeds, coordinates, and runtimes
