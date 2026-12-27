# Dynamical Robustness, Regime Transitions, and Asynchronous Convergence Under Deterministic Spatial Mixing of Elementary Cellular Automata

Debaditya Das

## Abstract

We investigate experimentally how deterministic spatial mixing between distinct Elementary Cellular Automata (ECAs) modifies defect robustness, macroscopic dynamical regimes, and asynchronous convergence properties. Working within the canonical set of 88 Wolfram minimal representative rules, we evaluate all 88 × 87 = 7,656 directed pairs (base rule A, foreign rule B) on a periodic one-dimensional lattice of constant width N = 1024, selected to satisfy exact infinite-lattice light-cone conditions over T = 250 synchronous steps. Two deterministic synchronous injection protocols are examined: transient one-shot injection over a centered contiguous block of width k ∈ {1, 3, 5, 9, 15} (Mode 1), and persistent injection in which foreign columns remain governed by rule B for the entire evolution, both as an isolated column (m = 1) and as uniformly spaced columns with period d ∈ {64, 32, 16, 8, 4, 2} corresponding to foreign fractions from 1.56% to 50.0% (Mode 2). Rules passing the Mode 2 persistent containment criterion (39 of 88) are subsequently evaluated against all 87 complementary minimal rules under equalized-horizon α-asynchronous updating (α ∈ {0.2, 0.5, 0.8}) using both global fixed-point convergence metrics and coupled-noise (common random numbers) perturbation containment.

Across Mode 1, changes in spatial block entropy exhibit negligible correlation with defect containment (r = −0.127), whereas full-cone Hamming distance (r = −0.934) and damage spread speed (r = −0.928) sharply separate ordered classes (I and II) from chaotic and complex classes (III and IV), with no rule occupying the containment interval (0.077, 0.686). Transitioning from transient to persistent single-column forcing reduces robust survivors from 65/88 to 39/88 as 26 Class II rules collapse under continuous boundary emission. Under uniform persistent mixing, pairs exhibiting complexity exceeding both parent rules (measured by normalized compression ratio) occur most frequently at sparse spacing d = 32 (13.6% of directed pairs), and several pairings of strictly Class II rules yield high-entropy, low-compressibility dynamics. Conversely, sparse or alternating Class II inclusions can collapse Class III and Class IV rules into uniform Class I states. Under coupled-noise asynchronous updating, 3 of the 39 synchronously robust rules (rules 23, 178, and 33) lose spatial containment, while 25 rules (8 Class I, 17 Class II) remain both spatially contained and frozen across base-rule sites once blinking foreign cells are excluded. Across all 39 × 87 mixed pairs in asynchronous mode, mean fixed-point convergence displays a non-monotonic dependence on foreign density, declining from 0.586 (m = 1) to 0.458 (d = 32) before rebounding to 0.562 at alternating spacing d = 2.

**Keywords:** elementary cellular automata, spatial rule mixing, defect robustness, asynchronous updating, phase transitions, convergence time, damage spreading

---

## 1. Introduction

Elementary Cellular Automata (ECAs) are discrete, one-dimensional, binary dynamical systems defined on a lattice of sites taking values in {0, 1}. Each site updates simultaneously according to a local Boolean transition function depending on its own state and those of its immediate left and right neighbors (neighborhood radius r = 1). Despite consisting of only 256 possible transition rules, ECAs span uniform fixed points (Class I), periodic and spatially localized structures (Class II), aperiodic chaotic evolution (Class III), and complex dynamics characterized by long-lived propagating structures (Class IV).

Classical analyses generally assume both spatial homogeneity (every cell obeys the same rule) and strict temporal synchrony (every cell updates simultaneously). Relaxing either assumption alters the stability landscape considerably. Spatial heterogeneity introduces stationary interfaces between incompatible local dynamics, which can act as passive scars, absorbing boundaries, continuous emitters of propagating defects, or sources of sustained frustration. Asynchronous updating breaks lockstep phase coherence, eliminating certain synchronous limit cycles while destabilizing delicate defect-balance mechanisms.

This study characterizes the empirical behavior of deterministic binary rule mixing across the minimal representative ECA space through four questions:

1. Which quantitative observables reliably detect localized perturbation growth without confounding chaotic macro-invariance or minor phase shifts?
2. How does rule robustness differ between a transient, one-shot foreign perturbation (Mode 1) and a persistent foreign column (Mode 2)?
3. How do macroscopic complexity, order, and dominance shift across uniformly spaced foreign rule densities ranging from isolated defects (0.10%) to alternating mixtures (50.0%)?
4. Which synchronously robust rules remain robust under asynchronous updating, and how does persistent rule mixing modify asynchronous fixed-point convergence?

---

## 2. Definitions and Methodology

### 2.1 Cellular Automaton Formulation and Symmetry Scope

Let $x(t) = (x_0(t), x_1(t), \dots, x_{N-1}(t)) \in \{0, 1\}^N$ denote a binary configuration at discrete step $t$ on a ring of size $N$ with periodic boundary conditions ($x_{-1} \equiv x_{N-1}$, $x_N \equiv x_0$). An ECA rule $f_R : \{0, 1\}^3 \to \{0, 1\}$ is indexed by its Wolfram code $R \in \{0, \dots, 255\}$, mapping the 3-bit neighborhood $(x_{i-1}, x_i, x_{i+1})$ to the output bit at position $4x_{i-1} + 2x_i + x_{i+1}$.

Under the dihedral symmetry group generated by spatial left–right reflection $L$ and binary state complementation $C$ ($0 \leftrightarrow 1$), the 256 rules partition into 88 equivalence classes represented by their numerically minimal members $\mathcal{R}_{88}$ (containing, by standard literature classification, 8 Class I, 65 Class II, 11 Class III, and 4 Class IV rules). Literature class labels are used solely for post-hoc stratification and never enter simulation or filtering criteria.

Because binary mixing experiments distinguish a majority base rule $A$ from a minority foreign rule $B$, the interaction is asymmetric. All pairwise sweeps therefore evaluate directed pairs $(A, B) \in \mathcal{R}_{88} \times \mathcal{R}_{88}$ with $A \ne B$, yielding $88 \times 87 = 7{,}656$ directed pairs. Note that single-rule equivalence does not extend to joint pairs under independent symmetry transformations (for example, pairing rule 110 with rule 184 differs dynamically from pairing the reflection of 110, rule 124, with rule 184). The scope of this study is accordingly restricted to the canonical minimal-representative directed pair set. At alternating spacing $d = 2$, $(A, B)$ and $(B, A)$ coincide up to a one-cell spatial shift and are treated as shift-symmetric duplicates when reporting distinct emergent pairs.

### 2.2 Lattice Sizing and Exact Light-Cone Conditions

Because ECA neighborhoods have radius $r = 1$, causal influence propagates by at most one site per synchronous step. On a periodic ring of width $N$ evolved for $T$ synchronous steps with a centered defect of initial width $k$, the maximum causal span of the defect is $k + 2T$. To prevent any cell within this entire defect cone from experiencing finite-size periodic correlation with the initial row, the ring must satisfy

$$N \ge k + 4T.$$

Similarly, an uncontaminated centered observation window of width $W_{\text{obs}}$ requires $N \ge W_{\text{obs}} + 2T$. Setting $T = 250$, $W_{\text{obs}} = 256$, and $k_{\max} = 15$ yields $k_{\max} + 4T = 1015$ and $W_{\text{obs}} + 2T = 756$. Choosing a constant lattice width of $N = 1024$ satisfies both inequalities strictly, rendering the observation window and complete single-defect cones mathematically identical to an infinite lattice $\mathbb{Z}$ for all synchronous Mode 1 and single-column Mode 2 evolutions. Furthermore, $N = 1024$ is an exact power-of-two multiple of every periodic spacing $d \in \{64, 32, 16, 8, 4, 2\}$, eliminating boundary seam irregularities across all uniform mixing layouts.

### 2.3 Synchronous Mixing Protocols

Every directed pair $(A, B)$ is evaluated from identical independent random initial rows $x(0)$ with initial density $\rho_0 = 0.5$. Let $x^A(t)$ denote the homogeneous base trajectory governed solely by $f_A$, and let $x^{A,B}(t)$ denote the injected trajectory.

1. Mode 1 (Transient one-shot injection). A centered contiguous block $I_k$ of odd width $k \in \{1, 3, 5, 9, 15\}$ applies foreign rule $f_B$ only on the initial transition $t = 0 \to 1$. For all $t \ge 1$, every site evolves strictly under $f_A$:

   $$x_i^{A,B}(1) = \begin{cases} f_B(x_{i-1}(0), x_i(0), x_{i+1}(0)), & i \in I_k, \\ f_A(x_{i-1}(0), x_i(0), x_{i+1}(0)), & i \notin I_k, \end{cases}$$

   and $x_i^{A,B}(t+1) = f_A(x_{i-1}^{A,B}(t), x_i^{A,B}(t), x_{i+1}^{A,B}(t))$ for $t \ge 1$. Each $(A, B, k)$ condition uses 20 independent initial rows.

2. Mode 2 (Persistent spatial injection). A fixed subset of foreign columns $F \subset \{0, \dots, N-1\}$ applies $f_B$ at every timestep $t = 0, \dots, T-1$, while its complement $F^c$ applies $f_A$:

   $$x_i^{A,B}(t+1) = \begin{cases} f_B(x_{i-1}^{A,B}(t), x_i^{A,B}(t), x_{i+1}^{A,B}(t)), & i \in F, \\ f_A(x_{i-1}^{A,B}(t), x_i^{A,B}(t), x_{i+1}^{A,B}(t)), & i \in F^c. \end{cases}$$

   Two spatial geometries are studied on $N = 1024$:
   - Isolated persistent column ($m = 1$): $F = \{511\}$ (foreign fraction $f = 1/1024 \approx 0.10\%$), evaluated over 16 initial rows per directed pair.
   - Uniform periodic columns: $F_d = \{0, d, 2d, \dots, N - d\}$ for $d \in \{64, 32, 16, 8, 4, 2\}$, corresponding to $m = N/d \in \{16, 32, 64, 128, 256, 512\}$ columns and foreign fractions $f = 1/d \in \{1.56\%, 3.13\%, 6.25\%, 12.50\%, 25.00\%, 50.00\%\}$, evaluated over 10 initial rows per directed pair.

Within each base rule $A$, all foreign rules $B$ share the same set of initial rows (paired blocking / common initial conditions) to reduce variance in cross-partner comparisons; distinct base rules draw statistically independent initial row ensembles.

### 2.4 Asynchronous Protocols

Asynchronous dynamics are evaluated under two standard stochastic schemes on the constant $N = 1024$ ring with persistent rule assignment ($f_B$ on $F$, $f_A$ on $F^c$):

1. $\alpha$-asynchronous updating (random independent): At each global clock step, every site independently updates according to its assigned rule with probability $\alpha \in \{0.2, 0.5, 0.8\}$ and retains its current state with probability $1 - \alpha$.
2. Fully asynchronous updating (random sequential): At each micro-step, a single site $i \in \{0, \dots, N-1\}$ is selected uniformly at random with replacement and updated immediately according to its assigned rule. One sweep consists of $N$ single-site update attempts.

To compare convergence times fairly across different values of $\alpha$, time is normalized in units of effective sweeps, defined as expected update attempts per site ($t_{\text{eff}} = t \cdot \alpha$ for $\alpha$-asynchronous runs, and $t_{\text{eff}} = \text{sweeps}$ for random sequential runs). Maximum simulation horizons are equalized by setting $t_{\max} = \text{round}(H / \alpha)$ clock steps for a common effective horizon $H$.

Three asynchronous studies are conducted:
- Single-rule convergence (39 Mode-2 robust base rules, no foreign rule): $\alpha \in \{0.2, 0.5, 0.8\}$ and random sequential, $H = 2{,}000$ effective sweeps, 30 seeds per rule and mode. (An exploratory Mode 1 single-rule asynchronous screen was also performed on the 65 Mode-1 survivors using $N = 256$ and unequalized $2{,}000$ clock steps; because its ring size and horizon differ, it is kept distinct from the standardized $N = 1024$ Mode 2 analyses.)
- Mixed-pair global convergence ($39 \times 87 = 3{,}393$ directed pairs): all 7 Mode 2 layouts ($m = 1$ and $d \in \{64, 32, 16, 8, 4, 2\}$), $\alpha \in \{0.2, 0.5, 0.8\}$, $H = 500$ effective sweeps, 8 seeds per configuration.
- Coupled-noise asynchronous defect containment ($39 \times 87 = 3{,}393$ directed pairs, $m = 1$): $\alpha \in \{0.2, 0.5, 0.8\}$, $H = 250$ effective sweeps (matching the synchronous horizon $T = 250$), 12 seeds per configuration. In this protocol, pure $A$ and mixed $A+B$ start from the identical initial row and share the exact same realization of random update decisions at every site and clock step (common random numbers). Any nonzero state difference between the two copies therefore originates strictly from the foreign column $B$ rather than independent updating noise.

### 2.5 Quantitative Observables and Classification Criteria

Let $\Delta_i(t) = \mathbf{1}[x_i^{A,B}(t) \ne x_i^A(t)]$ denote the binary difference configuration. All steady-state entropy, density, activity, and compression metrics are averaged over the final $W_t$ steps ($W_t = 50$ synchronous; $W_t = 40$ asynchronous mixed).

#### Macroscopic complexity metrics
- Mean density $\rho = \langle x_i(t) \rangle$ and single-cell Shannon entropy $H_1(\rho) = -\rho \log_2 \rho - (1-\rho)\log_2(1-\rho)$.
- Normalized spatial block entropy of block length $L = 4$: $h_4 = H_4 / 4$, where $H_L = -\sum_{s \in \{0,1\}^L} p(s)\log_2 p(s)$ is computed from empirical sliding-window frequencies over the measurement window.
- Empirical entropy rate: $\Delta h = H_4 - H_3$.
- Normalized lossless compression ratio $C_{\text{zlib}}$, defined as the ratio of compressed byte length (Deflate level 1) to raw bit-packed byte length of the steady-state binary spacetime block. Because header overhead slightly scales with block size, values are always compared within identical observation dimensions ($W_{\text{obs}} = 256$ for single-defect Mode 1/Mode 2 baselines; $W_{\text{obs}} = 1024$ for uniform periodic mixing).
- Activity $a$: in synchronous runs, the fraction of cells changing state between consecutive rows; in asynchronous runs, the fraction of unstable sites $u_i(t) = \mathbf{1}[f_{r(i)}(x_{i-1}, x_i, x_{i+1}) \ne x_i]$.

#### Microscopic damage, containment, and conditioning
Trials in which the foreign rule happens to produce identical outputs to the base rule on every injected site throughout the perturbation period introduce no actual disturbance. To avoid inflating robustness scores with null perturbations, conditional metrics restrict to non-trivial trials: those with $\sum_i \Delta_i(1) > 0$ in Mode 1, and those with $\sum_{t=1}^T \sum_i \Delta_i(t) > 0$ in Mode 2 (both synchronous and coupled-noise asynchronous).

At final time $T$, the inclusive damage span width $w(T)$ is defined as $i_{\max} - i_{\min} + 1$ across all sites with $\Delta_i(T) = 1$, or $0$ if $\Delta(\cdot, T) \equiv 0$. The effective spread speed (per side, in cells per effective step) is

$$v = \max\!\left(0,\; \frac{w(T) - k}{2(T - 1)}\right),$$

with $k = 1$ for $m = 1$ runs. Spatial Hamming distances are measured in three variants: inside the centered observation window ($d_{\text{win}}$), normalized by the full causal cone width $k + 2T$ ($d_{\text{cone}}$), and restricted strictly to base-rule sites $F^c$ ($d_{\text{base}}$). Excluding $F$ prevents intrinsic state differences on permanently foreign columns from being misattributed to disruption of the base rule.

#### Robustness gating criteria
A non-trivial trial is classified as:
- exact-healed if $w(T) = 0$;
- contained if $w(T) \le k + 12$ or $v \le 0.05$;
- macroscopically preserved if $|\Delta h_4| \le 0.05$ and $|\Delta \rho| \le 0.05$.

A base rule passes the Mode 1 synchronous gate if its conditional containment rate across all foreign rules, seeds, and $k \in \{1, 3, 5\}$ satisfies $R_{\text{cont}}(A) \ge 0.90$. It passes the Mode 2 synchronous gate if $R_{\text{cont}}(A) \ge 0.90$ for the persistent column $m = 1$. In coupled-noise asynchronous testing, a rule passes asynchronous containment if $R_{\text{cont}}^{\text{async}}(A) \ge 0.90$ pooled across $\alpha \in \{0.2, 0.5, 0.8\}$, and passes base-only convergence if its base-rule sites $F^c$ are completely free of unstable sites at $H = 250$ in at least $90\%$ of trials. Because the $0.90$ cutoff is an operational criterion rather than a theoretical invariant, full threshold sensitivity is evaluated across $[0.10, 1.00]$.

#### Uniform periodic mixing regime classification
For each directed pair and spacing $(A, B, d)$, comparison of mixed compression ratio $C_M$, block entropy $h_{4,M}$, density $\rho_M$, and base-only Hamming distance $d_{\text{base}}$ against pure baselines $A$ and $B$ assigns one mutually exclusive regime label:
- emergent_complex: $C_M > \max(C_A, C_B) + 0.05$;
- order_induced: $C_M < \min(C_A, C_B) - 0.05$;
- base_dominant: $|C_M - C_A| \le 0.05$, $|h_{4,M} - h_{4,A}| \le 0.05$, and $d_{\text{base}} \le 0.08$;
- foreign_takeover: $|C_M - C_B| \le 0.05$, $|h_{4,M} - h_{4,B}| \le 0.05$, and $|\rho_M - \rho_B| \le 0.08$;
- intermediate: all remaining configurations.

#### Asynchronous fixed-point convergence and right-censoring
A configuration reaches an exact absorbing fixed point when $u_i(t) = 0$ for all sites $i$ under their respective assigned rules. In random-sequential updates, instability of the updated site $i$ itself is explicitly re-evaluated after each update, because certain rules allow $f(x_{i-1}, f(x_{i-1}, x_i, x_{i+1}), x_{i+1}) \ne f(x_{i-1}, x_i, x_{i+1})$.

Runs that do not hit a fixed point before effective horizon $H$ are treated as right-censored rather than discarded or assigned artificial convergence times. We report the observed convergence fraction $f_{\text{conv}}$, the non-parametric Kaplan–Meier survival function $S(t) = \Pr(T_c > t)$, the restricted mean survival time $\text{RMST}(H) = \int_0^H S(t)\,dt$ (mean convergence time capped at $H$), and the residual unstable site fraction $a_\infty$ over the final window. Because a single persistent foreign column can oscillate indefinitely against an otherwise frozen homogeneous background (for example, any rule with $f_B(0,0,0) = 1$ and $f_B(0,1,0) = 0$ blinks continuously on rule 0's all-zero lattice), coupled-noise containment explicitly separates global freezing ($u_i = 0$ for all $i$) from base-only freezing ($u_i = 0$ for all $i \in F^c$).

---

## 3. Experimental Results

### 3.1 Homogeneous Synchronous Baselines

Table 1 summarizes baseline observables across the 88 minimal representative ECAs grouped by literature Wolfram class ($W_{\text{obs}} = 256$, $T = 250$).

| Class | Rules | Density $\rho$ | $H_1$ | $H_4 / 4$ | $\Delta h$ | Activity | $C_{\text{zlib}}$ ($W_{\text{obs}}=256$) | $C_{\text{zlib}}$ ($W_{\text{obs}}=1024$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| I | 8 | 0.000 ± 0.000 | 0.000 | 0.000 ± 0.000 | 0.000 | 0.000 | 0.017 ± 0.000 | 0.008 ± 0.000 |
| II | 65 | 0.379 ± 0.149 | 0.883 | 0.704 ± 0.176 | 0.585 | 0.425 | 0.149 ± 0.116 | 0.108 ± 0.088 |
| III | 11 | 0.443 ± 0.103 | 0.961 | 0.903 ± 0.119 | 0.866 | 0.504 | 0.903 ± 0.131 | 0.890 ± 0.138 |
| IV | 4 | 0.480 ± 0.081 | 0.984 | 0.941 ± 0.046 | 0.855 | 0.567 | 0.681 ± 0.291 | 0.648 ± 0.307 |

Spatial block entropy $h_4$ increases monotonically on average across classes I through IV, but fails to separate periodic or shift-based Class II rules (such as rules 15, 51, 170, and 204, which exhibit $h_4 \approx 1.0$) from chaotic Class III rules. By contrast, $C_{\text{zlib}}$ assigns markedly lower values to periodic Class II configurations (mean 0.149 vs. 0.903 for Class III and 0.681 for Class IV).

![Homogeneous synchronous baselines for all 88 minimal representative ECAs sorted by normalized spatial block entropy](results/mode1/figures/sync_baseline_overview.png)

### 3.2 Mode 1: One-Shot Injection and Metric Validity

Table 2 reports weighted conditional metrics across non-trivial trials as foreign block width $k$ sweeps from 1 to 15.

| Class | $k$ | Non-trivial fraction | Containment | Exact heal | Macro preserve | Spread speed $v$ | $d_{\text{cone}}$ | $|\Delta h_4|$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| I | 1 | 0.403 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| I | 3 | 0.727 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| I | 5 | 0.856 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| I | 9 | 0.957 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| I | 15 | 0.984 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| II | 1 | 0.439 | 0.970 | 0.253 | 1.000 | 0.008 | 0.006 | 0.003 |
| II | 3 | 0.782 | 0.970 | 0.197 | 0.999 | 0.007 | 0.008 | 0.003 |
| II | 5 | 0.897 | 0.967 | 0.154 | 0.999 | 0.008 | 0.010 | 0.003 |
| II | 9 | 0.967 | 0.960 | 0.101 | 0.996 | 0.011 | 0.014 | 0.004 |
| II | 15 | 0.990 | 0.950 | 0.062 | 0.990 | 0.014 | 0.020 | 0.006 |
| III | 1 | 0.461 | 0.037 | 0.037 | 1.000 | 0.817 | 0.278 | 0.003 |
| III | 3 | 0.789 | 0.023 | 0.023 | 1.000 | 0.823 | 0.287 | 0.004 |
| III | 5 | 0.904 | 0.013 | 0.013 | 1.000 | 0.833 | 0.313 | 0.004 |
| III | 9 | 0.971 | 0.005 | 0.005 | 1.000 | 0.840 | 0.349 | 0.004 |
| III | 15 | 0.991 | 0.002 | 0.002 | 1.000 | 0.841 | 0.380 | 0.004 |
| IV | 1 | 0.443 | 0.040 | 0.016 | 1.000 | 0.417 | 0.193 | 0.004 |
| IV | 3 | 0.773 | 0.022 | 0.017 | 1.000 | 0.409 | 0.191 | 0.004 |
| IV | 5 | 0.882 | 0.021 | 0.019 | 1.000 | 0.403 | 0.188 | 0.004 |
| IV | 9 | 0.961 | 0.010 | 0.008 | 1.000 | 0.402 | 0.192 | 0.004 |
| IV | 15 | 0.990 | 0.003 | 0.003 | 1.000 | 0.403 | 0.195 | 0.004 |

Three patterns emerge from the Mode 1 sweep. First, conditioning on non-trivial perturbations is essential at small $k$: when $k = 1$, more than half of all random initial rows (53.9% to 59.7%) produce identical outputs under $f_A$ and $f_B$, injecting no disturbance. Second, Class I rules absorb every foreign block size with exact self-healing equal to 1.000, whereas Class II rules maintain high spatial containment (0.970 to 0.950) while their exact self-healing probability declines smoothly with disturbance width from 0.253 ($k = 1$) to 0.062 ($k = 15$). Third, Class III and Class IV rules fail containment even at $k = 1$, with distinct characteristic spread speeds: Class III disturbances expand near the causal limit ($v \approx 0.82$ to $0.84$), whereas Class IV disturbances propagate at intermediate velocities ($v \approx 0.40$ to $0.42$).

Evaluating Pearson correlations across all 88 rules (pooled over $k \in \{1, 3, 5\}$) confirms the inadequacy of entropy shift for localized perturbation detection:

| Metric | Correlation $r$ with $R_{\text{cont}}$ |
|---|---:|
| Window Hamming distance $d_{\text{win}}$ | −0.938 |
| Full-cone Hamming distance $d_{\text{cone}}$ | −0.934 |
| Spread speed $v$ | −0.928 |
| Density shift $|\Delta \rho|$ | −0.548 |
| Exact heal rate | +0.324 |
| Spatial block entropy shift $|\Delta h_4|$ | −0.127 |

Across all 88 rules, the maximum average $|\Delta h_4|$ is 0.0119 bits, and chaotic rules 60, 90, 105, and 150 exhibit $|\Delta h_4| \approx 0.0001$ bits despite full-cone damage expansion. Consequently, all 23 rules failing Mode 1 containment (8 Class II, 11 Class III, and 4 Class IV) retain macro-preservation rates between 0.971 and 1.000.

Three edge cases further distinguish spread speed and full-cone Hamming from fixed-window Hamming alone:

- Sparse propagating defects in rules 9 ($R_{\text{cont}} = 0.703$, $v = 0.052$, $d_{\text{win}} = 0.0116$) and 43 ($R_{\text{cont}} = 0.890$, $v = 0.024$, $d_{\text{win}} = 0.0084$) yield lower window Hamming distances than stationary localized defects in rule 1 ($R_{\text{cont}} = 1.000$, $v = 0.0017$, $d_{\text{win}} = 0.0141$).
- Pure advection/shift rules 15, 170, and 154 translate the defect outside the fixed 256-cell observation window by $T = 250$, giving $d_{\text{win}} = 0.0000$ while retaining nonzero $d_{\text{cone}} \in [0.0036, 0.0053]$.
- Permanent localized scars yield small Hamming distances, requiring the exact zero-width condition ($w(T) = 0$) to separate true healing (Class I) from defect trapping (Class II).

![Directed 88 by 87 Mode 1 robustness matrices at k equals 5](results/mode1/figures/sync_robustness_matrices_k5.png)

![Mode 1 containment, exact self-healing, and macro-pattern preservation as functions of foreign block width k](results/mode1/figures/robustness_vs_k.png)

![Representative Mode 1 spacetime diagrams comparing pure base evolution, injected evolution, and pointwise differences](results/mode1/figures/contact_sheet_mode1_k5.png)

### 3.3 Mode 2: Persistent Single-Column Forcing and Threshold Sensitivity

Imposing a single persistent foreign column ($m = 1$) reduces the number of robust rules passing the 0.90 containment gate from 65/88 (Mode 1) to 39/88 (Mode 2). Table 3 documents the sensitivity of both synchronous gates and the subsequent asynchronous containment gate across thresholds from 0.10 to 1.00.

| Threshold | Mode 1 sync (of 88) | Mode 2 sync $m=1$ (of 88) | Async CRN $m=1$ (of 39 Mode-2 survivors) |
|---:|---|---|---:|
| 0.10 | 73 (I: 8, II: 65) | 42 (I: 8, II: 34) | — |
| 0.50 | 73 (I: 8, II: 65) | 40 (I: 8, II: 32) | 37 |
| 0.70 | 71 (I: 8, II: 63) | 40 (I: 8, II: 32) | 36 |
| 0.80 | 68 (I: 8, II: 60) | 40 (I: 8, II: 32) | 36 |
| 0.85 | 66 (I: 8, II: 58) | 39 (I: 8, II: 31) | 36 |
| 0.90 | 65 (I: 8, II: 57) | 39 (I: 8, II: 31) | 36 |
| 0.95 | 63 (I: 8, II: 55) | 38 (I: 8, II: 30) | 33 |
| 0.99 | 60 (I: 8, II: 52) | 37 (I: 8, II: 29) | 33 |
| 1.00 | 58 (I: 8, II: 50) | 37 (I: 8, II: 29) | 33 |

No Class III or Class IV rule passes at any threshold above 0.10 in either mode. In Mode 1, a wide empty gap separates the highest-scoring Class III rule (rule 18, $R_{\text{cont}} = 0.077$) from the lowest-scoring Class II rule (rule 25, $R_{\text{cont}} = 0.686$). In Mode 2, 37 of the 39 passing rules achieve exact containment of 1.0000 across all foreign rules and initial conditions; only rules 172 ($R_{\text{cont}} = 0.9880$, $v = 0.0023$) and 73 ($R_{\text{cont}} = 0.9336$, $v = 0.0221$) fall strictly between 0.90 and 1.00. Exact healing drops to 0/88 in Mode 2 because the foreign column repeatedly refreshes its output against the base lattice.

The 39 rules surviving Mode 2 persistent forcing consist of:
- Class I (8): 0, 8, 32, 40, 128, 136, 160, 168.
- Class II (31): 1, 4, 5, 12, 13, 19, 23, 28, 29, 33, 36, 44, 50, 51, 72, 73, 76, 77, 78, 94, 104, 108, 132, 140, 156, 164, 172, 178, 200, 204, 232.

Exactly 26 Class II rules that passed Mode 1 collapsed under persistent forcing (Table 4). Twenty-four of these dropped to containment at or below 0.060 with spread speeds between 0.232 and 0.546.

| Rule | Mode 1 $R_{\text{cont}}$ | Mode 2 $R_{\text{cont}}$ | Mode 2 speed $v$ | Mode 2 $d_{\text{cone}}$ |
|---:|---:|---:|---:|---:|
| 154 | 1.000 | 0.000 | 0.495 | 0.222 |
| 170 | 1.000 | 0.000 | 0.494 | 0.233 |
| 27 | 1.000 | 0.000 | 0.248 | 0.124 |
| 15 | 1.000 | 0.000 | 0.494 | 0.234 |
| 74 | 0.995 | 0.001 | 0.536 | 0.201 |
| 38 | 1.000 | 0.001 | 0.480 | 0.141 |
| 56 | 1.000 | 0.001 | 0.513 | 0.213 |
| 42 | 1.000 | 0.001 | 0.491 | 0.204 |
| 138 | 1.000 | 0.002 | 0.487 | 0.205 |
| 26 | 0.998 | 0.002 | 0.497 | 0.212 |
| 134 | 0.962 | 0.003 | 0.544 | 0.173 |
| 11 | 0.962 | 0.004 | 0.546 | 0.274 |
| 6 | 1.000 | 0.004 | 0.529 | 0.156 |
| 10 | 1.000 | 0.006 | 0.481 | 0.153 |
| 24 | 1.000 | 0.009 | 0.481 | 0.129 |
| 152 | 1.000 | 0.012 | 0.480 | 0.131 |
| 35 | 1.000 | 0.014 | 0.288 | 0.142 |
| 3 | 1.000 | 0.017 | 0.240 | 0.100 |
| 7 | 1.000 | 0.025 | 0.232 | 0.117 |
| 34 | 1.000 | 0.039 | 0.464 | 0.151 |
| 162 | 1.000 | 0.045 | 0.468 | 0.177 |
| 130 | 1.000 | 0.050 | 0.445 | 0.105 |
| 46 | 1.000 | 0.059 | 0.454 | 0.167 |
| 2 | 1.000 | 0.060 | 0.434 | 0.093 |
| 58 | 0.959 | 0.201 | 0.394 | 0.198 |
| 37 | 0.918 | 0.822 | 0.028 | 0.014 |

![Comparison of Mode 1 and Mode 2 conditional containment rates across all 88 minimal representative rules](results/mode2/figures/mode1_vs_mode2_scatter.png)

### 3.4 Mode 2 Uniform Periodic Mixing

Across all 7,656 directed pairs and six periodic spacings ($45{,}936$ rule–spacing configurations on $N = 1024$), Table 5 summarizes the distribution of macroscopic mixing regimes.

| Spacing $d$ (foreign share) | base_dominant | intermediate | emergent_complex | order_induced | foreign_takeover |
|---|---:|---:|---:|---:|---:|
| 64 (1.56%) | 2,888 (37.7%) | 3,274 (42.8%) | 851 (11.1%) | 416 (5.4%) | 227 (3.0%) |
| 32 (3.13%) | 2,381 (31.1%) | 3,617 (47.2%) | 1,039 (13.6%) | 375 (4.9%) | 244 (3.2%) |
| 16 (6.25%) | 1,845 (24.1%) | 4,135 (54.0%) | 916 (12.0%) | 463 (6.0%) | 297 (3.9%) |
| 8 (12.50%) | 1,235 (16.1%) | 4,868 (63.6%) | 731 (9.5%) | 521 (6.8%) | 301 (3.9%) |
| 4 (25.00%) | 697 (9.1%) | 5,420 (70.8%) | 476 (6.2%) | 666 (8.7%) | 397 (5.2%) |
| 2 (50.00%) | 339 (4.4%) | 5,280 (69.0%) | 593 (7.7%) | 777 (10.1%) | 667 (8.7%) |

As foreign rule density rises from 1.56% to 50.0%, base_dominant configurations decline monotonically from 37.7% to 4.4%, while foreign_takeover (3.0% to 8.7%) and order_induced (5.4% to 10.1%) increase. Notably, emergent_complex configurations do not peak at the 50/50 mixture; instead, they reach their maximum at sparse spacing $d = 32$ (3.13% foreign sites, 1,039 directed pairs).

Table 6 lists the strongest distinct emergent pairs formed solely from ordered Class II parents ($C_M > \max(C_A, C_B) + 0.05$).

| Rule $A$ | Rule $B$ | $d$ | $C_A$ | $C_B$ | $C_M$ | Gain | $h_{4,M}$ | $\Delta h_M$ | $d_{\text{base}}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 29 (II) | 164 (II) | 2 | 0.054 | 0.026 | 0.882 | +0.828 | 0.965 | 0.932 | 0.491 |
| 37 (II) | 58 (II) | 4 | 0.043 | 0.114 | 0.910 | +0.796 | 0.960 | 0.950 | 0.474 |
| 37 (II) | 62 (II) | 8 | 0.043 | 0.120 | 0.912 | +0.792 | 0.967 | 0.951 | 0.494 |
| 15 (II) | 154 (II) | 2 | 0.201 | 0.212 | 1.002 | +0.790 | 1.000 | 1.000 | 0.491 |
| 28 (II) | 184 (II) | 2 | 0.042 | 0.102 | 0.890 | +0.787 | 0.983 | 0.967 | 0.506 |
| 154 (II) | 170 (II) | 16 | 0.212 | 0.204 | 0.998 | +0.787 | 0.999 | 0.999 | 0.121 |
| 94 (II) | 184 (II) | 2 | 0.068 | 0.102 | 0.882 | +0.780 | 0.977 | 0.950 | 0.490 |
| 37 (II) | 57 (II) | 4 | 0.043 | 0.091 | 0.843 | +0.752 | 0.944 | 0.925 | 0.481 |
| 37 (II) | 104 (II) | 2 | 0.043 | 0.027 | 0.788 | +0.746 | 0.913 | 0.843 | 0.509 |
| 37 (II) | 232 (II) | 2 | 0.043 | 0.031 | 0.786 | +0.743 | 0.940 | 0.874 | 0.500 |

Mixing operates symmetrically in the opposite direction as well. Introducing sparse or alternating Class II rules into Class III or Class IV base rules can collapse complex dynamics completely to uniform fixed states ($C_M = 0.008$, $h_{4,M} = 0.000$):

| Base $A$ | Foreign $B$ | $d$ (foreign share) | $C_A$ | $C_B$ | $C_M$ | $h_{4,M}$ |
|---:|---:|---:|---:|---:|---:|---:|
| 106 (IV) | 184 (II) | 64 (1.56%) | 1.000 | 0.102 | 0.008 | 0.000 |
| 106 (IV) | 24 (II) | 32 (3.13%) | 1.000 | 0.131 | 0.008 | 0.000 |
| 106 (IV) | 56 (II) | 16 (6.25%) | 1.000 | 0.145 | 0.008 | 0.000 |
| 60 (III) | 2, 6, 34, 38, 134 (II) | 2 (50.00%) | 1.002 | 0.125–0.168 | 0.008 | 0.000 |

![Distribution of mixing regimes across uniform foreign column spacings on N equals 1024](results/mode2/figures/uniform_regime_breakdown.png)

![Directed Mode 2 matrices for single-column containment and alternating d equals 2 compressibility](results/mode2/figures/mode2_matrices.png)

![Spacetime diagrams of five Class II plus Class II pairs generating high-complexity mixed dynamics](results/mode2/figures/mode2_top_emergent.png)

### 3.5 Homogeneous Asynchronous Convergence of Mode-2 Survivors

Evaluating the 39 Mode-2 robust base rules alone on $N = 1024$ with equalized horizon $H = 2{,}000$ effective sweeps yields consistent convergence partitions across all four asynchronous schemes (Table 8).

| Asynchronous scheme | Always converges ($f_{\text{conv}}=1$) | Partial | Never converges ($f_{\text{conv}}=0$) | Median RMST (eff. sweeps) | Mean residual $a_\infty$ |
|---|---:|---:|---:|---:|---:|
| $\alpha = 0.2$ | 28 | 0 | 11 | 8.027 | 0.093 |
| $\alpha = 0.5$ | 28 | 0 | 11 | 7.633 | 0.110 |
| $\alpha = 0.8$ | 27 | 0 | 12 | 7.707 | 0.160 |
| Random sequential | 28 | 1 | 10 | 9.208 | 0.108 |

At $\alpha = 0.5$, the 11 non-converging rules are all Class II rules sustaining asynchronous oscillations: 51 ($a_\infty = 1.000$), 19 (0.885), 33 (0.700), 1 (0.616), 178 (0.288), 23 (0.285), 29 (0.142), 28 (0.135), 156 (0.132), 73 (0.053), and 108 (0.043). Rule 50 transitions across $\alpha$: it converges reliably at $\alpha = 0.2$ and $\alpha = 0.5$ under $H = 2{,}000$ but remains active at $\alpha = 0.8$.

### 3.6 Asynchronous Binary Mixing ($39 \times 87$ Directed Pairs)

Testing the 39 Mode-2 survivors against all 87 complementary minimal rules across all 7 persistent layouts ($N = 1024$, $H = 500$ effective sweeps) reveals a pronounced U-shaped dependence of fixed-point convergence on foreign density across every tested value of $\alpha$ (Table 9).

| Layout (foreign share) | $\alpha=0.2$ mean $f_{\text{conv}}$ | $\alpha=0.5$ mean $f_{\text{conv}}$ | $\alpha=0.8$ mean $f_{\text{conv}}$ | $\alpha=0.5$ always (1.0) | $\alpha=0.5$ never (0.0) | $\alpha=0.5$ mean $a_\infty$ | $\alpha=0.5$ mean $C_{\text{zlib}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| $m=1$ (0.10%) | 0.587 | 0.586 | 0.565 | 47.6% | 33.8% | 0.110 | 0.207 |
| $d=64$ (1.56%) | 0.465 | 0.465 | 0.447 | 45.6% | 50.3% | 0.112 | 0.225 |
| $d=32$ (3.13%) | 0.471 | 0.458 | 0.439 | 45.6% | 53.3% | 0.112 | 0.236 |
| $d=16$ (6.25%) | 0.482 | 0.470 | 0.438 | 46.5% | 52.3% | 0.115 | 0.249 |
| $d=8$ (12.50%) | 0.483 | 0.476 | 0.447 | 47.0% | 52.0% | 0.122 | 0.270 |
| $d=4$ (25.00%) | 0.483 | 0.478 | 0.454 | 47.6% | 51.8% | 0.135 | 0.283 |
| $d=2$ (50.00%) | 0.570 | 0.562 | 0.547 | 55.9% | 43.5% | 0.161 | 0.311 |

Two opposing regime flips occur at the extremes of the layout sweep:
- Single-column destabilization ($m = 1$, pure $f_{\text{conv}} = 1.0 \to$ mixed $f_{\text{conv}} = 0.0$): 185/2,436 pairs (7.6%) at $\alpha = 0.2$, 189/2,436 (7.8%) at $\alpha = 0.5$, and 168/2,349 (7.2%) at $\alpha = 0.8$.
- Alternating stabilization ($d = 2$, pure $f_{\text{conv}} = 0.0 \to$ mixed $f_{\text{conv}} = 1.0$): 324/957 pairs (33.9%) at $\alpha = 0.2$, 312/957 (32.6%) at $\alpha = 0.5$, and 316/1,044 (30.3%) at $\alpha = 0.8$.

Averaged over all 87 foreign rules and 7 layouts at $\alpha = 0.5$, the highest mean convergence fractions belong to rules 72 (0.835), 4 (0.833), 132 (0.830), 136 (0.829), 8 (0.828), 128 (0.828), 0 (0.828), 164 (0.825), 160 (0.813), 36 (0.812), 168 (0.806), 40 (0.802), 32 (0.801), and 104 (0.799). Rules 51 and 33 record 0.000 across every partner and layout.

![Mean convergence fraction, residual activity, and base-rule convergence heatmap for 39 by 87 Mode 2 asynchronous mixing](results/mode2/figures/async_mix_summary.png)

### 3.7 Coupled-Noise Asynchronous Containment ($m = 1$)

Global fixed-point convergence penalizes rules whose base sites freeze completely when an isolated foreign column oscillates indefinitely (for instance, rule 0 achieves global $f_{\text{conv}} = 0.828$ while its base-only frozen fraction is 1.000). Coupled-noise testing with common random numbers isolates actual spatial invasion of $B$ into $A$ across all 39 Mode-2 survivors ($10{,}179$ rule–partner–$\alpha$ summaries, $122{,}148$ paired runs, 0 periodic boundary wraps).

Combining spatial containment ($R_{\text{cont}}^{\text{async}} \ge 0.90$) and base-only freezing ($\ge 0.90$) partitions the 39 Mode-2 survivors into three distinct categories:

1. Robust across sync and async, convergent (25/88 rules: 8 Class I, 17 Class II). All 8 Class I rules (0, 8, 32, 40, 128, 136, 160, 168) and 13 Class II rules (4, 12, 36, 72, 76, 77, 104, 132, 140, 164, 200, 204, 232) attain 1.000 containment and 1.000 base-only freezing. Four additional Class II rules achieve 1.000 containment with base-only freezing above 0.90: 172 (0.971), 44 (0.966), 78 (0.951), and 13 (0.920).
2. Robust across sync and async, contained but active (11/88 rules, all Class II): 94 ($R_{\text{cont}}^{\text{async}} = 1.000$, base-frozen $= 0.896$), 5 (1.000, 0.888), 28 (1.000, 0.000), 29 (1.000, 0.000), 51 (1.000, 0.000), 73 (1.000, 0.000), 108 (1.000, 0.000), 156 (1.000, 0.000), 19 (0.942, 0.000), 50 (0.937, 0.468), and 1 (0.917, 0.000).
3. Synchronously robust but broken under asynchronous updating (3/88 rules, all Class II). Table 10 contrasts these three failures alongside representative $\alpha$-sensitive rules.

| Rule | Sync M1 $R_{\text{cont}}$ | Sync M2 $R_{\text{cont}}$ | Async $R_{\text{cont}}$ ($\alpha=0.2$) | Async $R_{\text{cont}}$ ($\alpha=0.5$) | Async $R_{\text{cont}}$ ($\alpha=0.8$) | Pooled async $R_{\text{cont}}$ | Async speed $v$ | Base frozen ($\alpha=0.2 / 0.5 / 0.8$) | Global frozen |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 / 1.000 / 1.000 | 0.828 |
| 19 | 1.000 | 1.000 | 0.893 | 0.946 | 0.987 | 0.942 | 0.018 | 0.000 / 0.000 / 0.000 | 0.000 |
| 50 | 1.000 | 1.000 | 1.000 | 0.946 | 0.875 | 0.937 | 0.012 | 0.743 / 0.662 / 0.000 | 0.458 |
| 1 | 1.000 | 1.000 | 0.761 | 0.990 | 0.999 | 0.917 | 0.017 | 0.000 / 0.000 / 0.000 | 0.000 |
| 23 | 1.000 | 1.000 | 0.595 | 0.232 | 0.706 | 0.510 | 0.061 | 0.000 / 0.000 / 0.000 | 0.000 |
| 178 | 1.000 | 1.000 | 0.568 | 0.210 | 0.704 | 0.493 | 0.062 | 0.000 / 0.000 / 0.000 | 0.000 |
| 33 | 1.000 | 1.000 | 0.028 | 0.004 | 0.000 | 0.011 | 0.194 | 0.000 / 0.000 / 0.000 | 0.000 |

Rules 23 and 178 exhibit a pronounced non-monotonic fragility minimum at intermediate synchrony ($\alpha = 0.5$), where containment falls to 0.232 and 0.210 respectively before recovering above 0.70 at $\alpha = 0.8$. Rule 33 loses containment almost completely at every tested $\alpha$ ($v = 0.194$). Rule 50 displays a monotonic loss of both containment (1.000 to 0.875) and base-only freezing (0.743 to 0.000) as $\alpha$ rises from 0.2 to 0.8, whereas rule 1 shows the inverse containment trend (0.761 at $\alpha = 0.2$ rising to 0.999 at $\alpha = 0.8$).

![Progressive robustness funnel from 88 minimal ECAs down to 25 sync-and-async convergent rules alongside the 39 Mode-2 survivors plotted by coupled-noise async containment and base-only frozen fraction](results/mode2/figures/async_robustness_funnel.png)

---

## 4. Discussion

The progressive filtering sequence (88 → 65 → 39 → 36 → 25) separates distinct mechanisms of dynamical fragility that are conflated under single-mode or entropy-only testing.

First, Mode 1 measures resilience to impulsive local perturbations, whereas Mode 2 measures stability against persistent boundary forcing. Nearly half of the Class II rules passing Mode 1 (26 of 57) fail Mode 2 because advective or shift-like transitions translate a single spark without amplification, whereas a permanently active foreign column acts as a continuous signal generator that overwrites the interior of the lattice.

Second, spatial mixing produces bidirectional class shifts rather than simple linear interpolation between parent behaviors. In the upward direction, pairings of strictly Class II rules—such as 29 + 164 ($d = 2$), 37 + 62 ($d = 8$), 37 + 58 ($d = 4$), and 28 + 184 ($d = 2$)—introduce frustrated rule boundaries that prevent periodic locking, raising normalized compressibility from below 0.12 to 0.88–1.00 and spatial block entropy above 0.96. Crucially, the overall prevalence of emergent complexity peaks at sparse spacing ($d = 32$, 3.13% foreign sites), showing that isolated periodic impurities can disrupt global order more broadly than dense 50/50 mixtures, which frequently collapse into short-period alternating motifs. In the downward direction, sparse Class II inclusions act as absorbing sinks that quench high-complexity dynamics, exemplified by Class IV rule 106 collapsing entirely to $h_4 = 0.000$ upon adding 1.56% rule 184.

Third, asynchronous updating reveals a qualitative distinction between synchronous defect trapping and noise-resilient stability. Under synchronous updates, rules 23, 178, and 33 trap persistent foreign defects indefinitely through alternating domain walls. When random update decisions break local phase lockstep, these protective walls become permeable—most severely for rule 33 across all $\alpha$, and non-monotonically at intermediate $\alpha = 0.5$ for rules 23 and 178.

Fourth, the U-shaped asynchronous convergence curve across $m = 1 \to d = 2$ reflects two competing structural effects. At sparse and moderate spacings ($d = 64$ through $d = 4$), foreign columns bisect extended $A$-domains into frustrated segments that sustain interface oscillations, lowering mean $f_{\text{conv}}$ from 0.586 to 0.458–0.478. At alternating spacing ($d = 2$), adjacency between $A$-sites disappears entirely; eliminating bulk $A$–$A$ coupling suppresses extended oscillations and allows approximately one-third of previously non-converging pairings (30.3%–33.9%) to settle into exact alternating fixed points.

Finally, separating base-only freezing from global freezing is necessary when evaluating persistent heterogeneous mixtures. A naive global fixed-point criterion misclassifies even maximally absorbing homogeneous rules (such as rule 0) as non-converging whenever an isolated foreign site oscillates locally without influencing any neighboring base site. Coupled-noise containment removes this artifact while preserving sensitivity to genuine asynchronous invasion.

---

## 5. Limitations

1. Minimal-representative pair restriction: Restricting both rules to the 88 minimal representatives omits distinct relative symmetry orientations (reflections and complements applied independently to one rule of a pair).
2. Threshold and finite-horizon choices: The containment threshold (0.90), margin parameters ($w \le k + 12$, $v \le 0.05$), compression emergence margin (0.05), and asynchronous effective horizons ($H = 2{,}000$, $H = 500$, $H = 250$) are operational choices. Sensitivity checks confirm that the primary robustness partitions remain stable across broad threshold intervals, though borderline Class II rules shift modestly near 0.90.
3. Distinguishing chaos from complex computation: Normalized compression ratio and spatial block entropy reliably separate uniform, periodic, and aperiodic dynamics, but do not by themselves distinguish Class III chaos from Class IV computation-capable glider interaction regimes.
4. Asynchronous update scope: Pairwise asynchronous mixing and coupled-noise containment were evaluated for $\alpha$-asynchronous updating ($\alpha \in \{0.2, 0.5, 0.8\}$); random-sequential updating was evaluated only on the 39 homogeneous Mode-2 survivors.
5. Sample sizes in screening sweeps: Asynchronous mixing used 8 initial rows per directed pair, layout, and $\alpha$, and coupled-noise containment used 12; fine-grained estimates for borderline transitions carry corresponding finite-sample uncertainty.
6. Mode 1 preliminary asynchronous screen: The initial asynchronous convergence pass on the 65 Mode-1 survivors used $N = 256$ and unequalized step limits and is therefore excluded from the standardized $N = 1024$ comparisons.

---

## 6. Conclusion

Deterministic spatial mixing across the canonical Elementary Cellular Automata produces sharply stratified robustness behavior and non-trivial bidirectional regime transitions. For localized perturbation robustness, spatial spread speed and full-cone Hamming distance are essential, whereas changes in spatial block entropy fail to discriminate ordered from chaotic rules. Requiring survival under transient forcing (Mode 1), persistent forcing (Mode 2), and coupled-noise asynchronous updating progressively narrows the 88 minimal rules to 65, 39, 36, and finally 25 rules that are both spatially contained and convergent across base-rule sites (8 Class I and 17 Class II). Persistent periodic rule mixing frequently generates aperiodic high-complexity dynamics from strictly Class II parents—peaking at sparse foreign density (3.13%)—while also enabling sparse inclusions to collapse Class III and Class IV rules into uniform order. Under asynchronous updating, foreign rule density induces a U-shaped convergence profile in which sparse inclusions destabilize otherwise convergent bases while alternating 50/50 mixtures decouple extended domains and stabilize roughly one-third of non-converging pairs.
