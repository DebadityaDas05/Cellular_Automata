# Cellular Automata Rule Mixing & Doping Explorer

A browser-based interactive laboratory for studying **Elementary Cellular Automata (ECA)** — specifically what happens when multiple rule-sets compete for control of different columns in the same spacetime lattice. Two interconnected tools let you explore this from two angles: a **Binary Rule Mixer** for head-to-head comparison, and a **Multi-Class Doping Experiment** for progressive, accumulative perturbation studies.

> No installation. No dependencies. Open an HTML file in Chrome, Edge, or Firefox and start experimenting immediately.

---

## Table of Contents

1. [Core Concepts](#core-concepts)
2. [Project Structure](#project-structure)
3. [Tool 1 — Binary Rule Mixer (`index.html`)](#tool-1--binary-rule-mixer-indexhtml)
4. [Tool 2 — Multi-Class Doping Experiment (`doping.html`)](#tool-2--multi-class-doping-experiment-dopinghtml)
5. [Quantitative Metrics](#quantitative-metrics)
6. [WebGL2 GPU Acceleration Engine](#webgl2-gpu-acceleration-engine)
7. [Python Research Toolkit (`ca_column_mixer.py`)](#python-research-toolkit-ca_column_mixerpy)
8. [Wolfram's 88 Fundamental Rules](#wolframs-88-fundamental-rules)
9. [Suggested Experiments](#suggested-experiments)
10. [Repository Structure](#repository-structure)

---

## Core Concepts

### Elementary Cellular Automata (ECA)

An ECA is a 1D grid of binary cells (`0` or `1`) that evolves in discrete time steps. Each cell's next state is determined by its **3-cell neighborhood** — itself plus its left and right neighbors — via a fixed lookup rule:

```
Neighborhood (L, C, R):  111  110  101  100  011  010  001  000
Rule number (e.g. 30):     0    0    0    1    1    1    1    0
```

The rule number (0–255) encodes the 8 possible outputs as a binary integer. Simulating T time steps of width-N lattice produces a **spacetime matrix** `S ∈ {0,1}^(T×N)` — the primary visual artifact.

### Wolfram's Four Classes

Wolfram classified the 256 ECA rules into four behavioral classes:

| Class | Behavior | Description | Example Rules |
|---|---|---|---|
| **I** | Fixed / Homogeneous | All cells converge to 0 or 1 regardless of initial conditions | 0, 8, 32, 128 |
| **II** | Periodic | Stable periodic or repeating patterns | 1–15, 50, 108, 184 |
| **III** | Chaotic | Pseudo-random, high entropy, aperiodic | 18, 30, 45, 90, 126, 150 |
| **IV** | Complex | Localized structures, gliders, computation | 54, 110 |

This project restricts its rule palette to Wolfram's **88 Fundamental Rules** — the canonical equivalence-class representatives from the full 256, eliminating trivially equivalent rules.

### Column-Wise Rule Mixing

The central idea of this project: instead of one rule governing the entire lattice, a **column mask** `M ∈ {0,1,...,K}^N` assigns a rule to each column `x` that persists across all time steps. The update equation becomes:

```
s(t+1, x) = R_mask[x]( s(t, x-1),  s(t, x),  s(t, x+1) )
```

where `R_mask[x]` is the rule assigned to column `x`. The mask is fixed — it doesn't change with time. This creates **spatial heterogeneity** in the lattice dynamics: different vertical stripes of the spacetime matrix evolve under different rules, but they all share the same row data at every time step, creating non-trivial coupling at column boundaries.

---

## Project Structure

```
sim multi class/
├── index.html            # Tool 1: Binary Rule Mixer
├── doping.html           # Tool 2: Multi-Class Doping Experiment
├── style.css             # Shared dark-mode glassmorphism styles
├── ca_column_mixer.py    # Standalone Python research toolkit
├── js/
│   ├── wolfram88.js      # Canonical 88-rule definitions + class assignments
│   ├── gl_engine.js      # WebGL2 discrete GPU acceleration engine
│   ├── app.js            # Binary Mixer application logic
│   └── doping_app.js     # Doping Experiment simulation + rendering engine
└── README.md
```

---

## Tool 1 — Binary Rule Mixer (`index.html`)

**Purpose:** Compare two rules side-by-side and observe the emergent pattern when they compete for columns. This is the fastest way to answer: *"What happens when I introduce Rule B into a Rule A lattice?"*

### Interface Overview

The UI is divided into three sections:
- **Left panel** — all simulation controls
- **Centre** — three spacetime canvases + mask strip + metrics
- **Bottom** — optional minimap for large grids

### Controls Reference

#### Simulation Setup

| Control | Options | What It Does |
|---|---|---|
| **Base Rule A** | Any of the 88 fundamental rules | The host rule — governs columns where the mask is 0 |
| **Affected / Target Rule B** | Any of the 88 fundamental rules | The perturbing rule — governs columns where the mask is 1 |
| **Column-Wise Mixing Mode** | 6 modes (see below) | Determines which columns use Rule B |

#### Column Mixing Modes

| Mode | How Columns Are Assigned | Best For |
|---|---|---|
| **Specific Chosen Columns** | You type exact column indices or ranges (e.g. `30, 60, 90-100`) | Localized impurity studies, domain walls |
| **Exact Count Random (k columns)** | Exactly `k` random columns are chosen via seeded Fisher-Yates — zero variance | Precise density-scaling experiments |
| **Random (probability p)** | Each column independently gets Rule B with probability `p` | Percolation threshold analysis |
| **Block Split** | Left half = Rule A, right half = Rule B | Interface collision / shockwave boundary studies |
| **Single Center Column** | Exactly one center column uses Rule B | Measuring perturbation propagation speed |
| **Striped (periodic 1:k)** | Every k-th column uses Rule B | Superlattice resonance and standing wave dynamics |

- For **Specific Chosen Columns**: enter indices separated by commas or spaces. Ranges like `80-90` are supported.
- The **ratio slider** (p) appears for Random, Exact Count Random, and Striped modes.

#### Initial Configuration

| Control | Options | Effect |
|---|---|---|
| **Initial Pattern Config** | Random / Single Bit / Periodic / Custom | Starting row for the simulation |
| **Initial Active Density (d)** | 5%–95% | Fraction of cells that start as 1 (for Random mode) |
| **Custom Binary String** | Any 0/1 string | Tiled across the full width (for Custom mode) |
| **Random Seed** | Any integer | Makes all random choices reproducible |

- `Random Binary` (default): each cell is 1 with probability `d`, controlled by the seed.
- `Single Active Bit`: one centered `1` surrounded by zeros — good for watching cone-shaped propagation.
- `Periodic (11001100...)`: repeating 4-cell pattern — highlights how rules interact with periodic forcing.
- `Custom Binary String`: tiled — a short string like `0001000` repeats across all N columns.

#### Scale & Viewport

| Setting | Details |
|---|---|
| **240 × 180 (Fast Preview)** | Default. Instant render, full grid visible |
| **1,000 × 1,000 (Medium Scale)** | Shows finer structure; viewport controls appear |
| **10,000 × 10,000 (Infinite Approximation)** | 100 million cells; viewport + minimap appear |

For grids larger than 240×180, a **200×200 viewport window** is rendered. Use the **Viewport Y slider** to pan through time and the **Viewport X slider** to pan spatially. The GPU renders viewport updates in **~0.1 ms** because the full matrix is cached in GPU VRAM.

### The Display Canvases

Four canvases are always rendered side-by-side:

| Canvas | Content | Color |
|---|---|---|
| **Base Rule** | Pure Rule A simulation | Blue (`#38bdf8`) |
| **Column-Mixed Pattern** | The mixed result (both rules active) | Purple (`#a855f7`) |
| **Affected Target Rule** | Pure Rule B simulation | Rose (`#f43f5e`) |
| **Mask** | Column assignment strip (blue = A, rose = B) | — |

All three simulations share the **same initial row** — so differences you see are entirely due to the rule assignment, not initial condition variation.

### Metrics Dashboard

Below the canvases, three metric cards show:
- **Shannon Block Entropy** `H` (0–3 bits) for each pattern
- **State Periodicity** `P` — exact cycle length if periodic, "Aperiodic" otherwise
- **Dominance verdict** — which rule's character wins out in the mixed result:
  - `Rule A Dominates` — mixed entropy ≈ base entropy
  - `Rule B Dominates` — mixed entropy ≈ target entropy
  - `Co-Dominant / Emergent Hybrid` — neither; a genuinely new behavior emerges

### Global Spacetime Minimap (large grids only)

When using 1,000×1,000 or 10,000×10,000 scale:
- A **360×240 minimap** renders a downsampled overview of the entire mixed-rule spacetime matrix.
- A **glowing cyan bounding box** shows exactly where your 200×200 viewport is located.
- **Click or drag on the minimap** to teleport the viewport to any location instantly.
- Coordinate readout: `Viewport Location: (x=4800..5000, t=5100..5300)`

### Export

Click **📷 Export Canvas PNG** to download a side-by-side composite image of all three patterns labeled with rule numbers.

---

## Tool 2 — Multi-Class Doping Experiment (`doping.html`)

**Purpose:** Understand how a stable base rule responds as foreign rules are introduced **progressively and accumulatively**. Each stage adds one more dopant, and all stages share the same initial row — so you're watching the lattice's behavior change purely due to increasing amounts of rule mixing.

### The Doping Model

```
Stage 0:  Base Rule A only                → pure host lattice (0% doped)
Stage 1:  Base A + Dopant D1              → d% of columns use D1
Stage 2:  Base A + D1 + D2               → 2d% of columns doped (split between D1 and D2)
Stage 3:  Base A + D1 + D2 + D3          → 3d% of columns doped
Stage k:  Base A + D1 + ... + Dk         → k×d% of columns doped (capped at ~95%)
```

The total doped fraction **accumulates** with each stage. All stages use the **same shared initial row** (controlled by seed), so entropy and pattern changes are entirely attributable to the doping.

### Controls Reference

#### Base Rule

Select the **host rule** (Rule A) that occupies all undoped columns at every stage.

#### Dopant Sequence

Each dopant is a row in the dopant list with three properties:

| Property | Range | Meaning |
|---|---|---|
| **Rule selector** | Any of the 88 fundamental rules | Which rule this dopant uses |
| **Weight (w)** | Any positive number | Relative column allocation share |
| **Color chip** | Auto-assigned | Visual identifier across views |

- Click **+ Add Dopant Rule** to append a new dopant to the sequence.
- Click **✕** on any dopant row to remove it.
- Dopants are added and simulated in order: Stage 1 has D1 only, Stage 2 has D1+D2, etc.

**Weight mechanics:** At Stage k with dopants D1…Dk, their weights are normalized. If weights are `[1, 2, 1]`, then D1 gets 25%, D2 gets 50%, D3 gets 25% of the doped columns at that stage.

#### Column Doping

| Control | Range | Meaning |
|---|---|---|
| **Doping per dopant (d)** | 5%–45% | How many additional columns each new dopant brings |
| **Column Assignment Mode** | Random / Striped / Block | How columns are spatially distributed |

**Density formula:** At Stage k, total doped fraction = `min(k × d, 95%)`. So with d=20%: Stage 1 = 20%, Stage 2 = 40%, Stage 3 = 60%, Stage 4 = 80%.

**Column Assignment Modes:**

| Mode | Spatial Layout |
|---|---|
| **Random** | Each dopant picks non-overlapping columns randomly (seeded) — most natural for studying disorder |
| **Striped** | Dopants occupy periodic repeating blocks — creates a superlattice pattern |
| **Block Split** | Base rule takes the left block, dopants divide the right block proportionally |

#### Initial Configuration

Same options as the Binary Mixer: **Random**, **Single Active Bit (center)**, **Periodic (11001100…)**, plus an **Initial Active Density** slider and **Random Seed** control. The seed is critical: changing it re-randomizes both the initial row and the column mask simultaneously.

Click **🎲** next to the seed field to randomize it.

#### Grid Scale

| Scale | Size | Use |
|---|---|---|
| **240 × 180** | Fast preview | Quick exploration, instant response |
| **1,000 × 1,000** | High detail | Seeing fine-grained entropy differences between stages |

### Display Modes

Switch between four tabs to examine stages from different perspectives:

#### 📜 Strip View
Stages laid out in a **horizontally scrollable row**, each as a compact card showing:
- Stage label + Wolfram class badge
- Subtitle (which rule was added, % doped)
- Color-coded column mask strip
- Spacetime matrix canvas
- Entropy `H` and period `P` metrics

Scroll right to see how the pattern transforms stage by stage. Hover a card to highlight it.

#### 📚 Stack View
Stages stacked **vertically**, each row with:
- A wide info column (stage name, class, large entropy number, period, active dopant color chips)
- The mask strip
- The full spacetime matrix canvas stretching across the remaining width

Good for reading entropy values carefully across many stages at once.

#### 🔍 Selector View
A **single large canvas** showing one stage at a time, with:
- Stage navigation buttons (one per stage)
- A stage slider bar to jump between stages
- Full metric readout: entropy, period, Wolfram class, doped fraction, active dopants

Use this for detailed visual inspection of any single stage.

#### ⚖️ Side-by-Side View
Two panels: **Stage 0 (base)** on the left, **selected stage** on the right, with:
- A vertical slider in the middle to pick which doped stage to compare
- Δ entropy indicator showing the entropy change from base
- Per-panel metrics for precise numerical comparison

Perfect for answering: *"How much did introducing D2 actually change things?"*

### Entropy Progression Chart

Always visible below the stage views regardless of display mode. A bar chart showing:
- One bar per stage (Stage 0 → Stage N)
- Bar color matches the detected **Wolfram class** (gray=I, blue=II, red=III, purple=IV)
- A **dashed trend line** connecting bar tops to show the trajectory
- Legend for all four classes

This is the fastest way to see if doping causes a **class transition** — e.g., a Class II base rule going chaotic (Class III) as dopants accumulate.

### Export

Click **📷 Export All Stages PNG** to download a composite image showing all stage matrices side-by-side in a single file.

---

## Quantitative Metrics

### Shannon Block Entropy `H`

Computed over **3-cell spatial blocks** in the second half of the simulation (to avoid transients):

```
H = − Σ p(b) × log₂ p(b)   for all 8 possible neighborhoods b ∈ {000…111}
```

Range: 0 to 3 bits. Interpretations:

| H range | Wolfram Class |
|---|---|
| H ≈ 0 | Class I (all cells same state) |
| H = 1.0–2.2, periodic | Class II (structured repeating patterns) |
| H > 2.2, aperiodic | Class III (pseudo-random chaos) |
| H = 1.5–2.2, aperiodic | Class IV (localized structures) |

### State Periodicity `P`

Exact cycle detection by checking if the last 120 rows of the simulation satisfy `row[t] = row[t + P]` for all `t`. Checks periods from P=1 to P=80. Reports:
- `P = 1`: Fixed-point (Class I)
- `P = 2..80`: Periodic (Class II) with exact cycle length
- `Aperiodic / High Period`: No cycle found → likely Class III or IV

### Rule Dominance (Binary Mixer only)

Compares `H_mix` to `H_A` and `H_B`:
- If `|H_mix − H_A| < 0.12` and `|H_mix − H_B| > 0.3`: **Rule A Dominates**
- If `|H_mix − H_B| < 0.12` and `|H_mix − H_A| > 0.3`: **Rule B Dominates**
- Otherwise: **Co-Dominant / Emergent Hybrid**

---

## WebGL2 GPU Acceleration Engine

`js/gl_engine.js` implements a full GPU rendering pipeline to make large-grid simulation practical in the browser.

### Architecture

1. **Context initialization** with `powerPreference: 'high-performance'` — forces the OS to assign the discrete NVIDIA/AMD GPU rather than integrated graphics.
2. **R8 texture upload** — the entire spacetime matrix (e.g. 10,000 × 10,000 = 100M cells) is flattened to a single-channel byte texture and uploaded to GPU VRAM once.
3. **GLSL `#version 300 es` fragment shader** — maps viewport UV coordinates to texture UV coordinates, reading cell values and outputting configurable colors (`u_color0` for 0-cells, `u_color1` for 1-cells).
4. **Viewport panning** — moving the viewport sliders passes a 2D `u_viewOffset` uniform to the shader. Zero CPU work, zero re-upload. Updates in ~0.1ms.

### Fallback

If WebGL2 is unavailable (browser settings, hardware), the engine silently falls back to CPU 2D Canvas rendering via `ImageData`. All features work — just slower for large grids.

### GPU Status Badge

The header shows which GPU is active (e.g. `⚡ Discrete GPU WebGL2: NVIDIA GeForce RTX...`), read from the `WEBGL_debug_renderer_info` extension.

---

## Python Research Toolkit (`ca_column_mixer.py`)

A standalone Python module for batch experiments, scripting, and Jupyter notebook integration. Requires: `numpy`, `matplotlib`.

### Running Standalone

```bash
python ca_column_mixer.py
```

Produces a side-by-side comparison plot of Rule A, Mixed, and Rule B with entropy metrics.

### Importing as a Module

```python
from ca_column_mixer import compare_patterns

# 10,000 × 10,000 experiment — exact count random columns
compare_patterns(
    rule_a=108,
    rule_b=30,
    width=10000,
    steps=10000,
    column_mode='random_count',
    mix_ratio=0.30,
    view_x=4900,
    view_y=5000,
    view_w=200,
    view_h=200,
    seed=42,
    save_fig="viewport_sample.png"
)
```

### Available Column Modes

| `column_mode` | Key Parameter | Description |
|---|---|---|
| `'specific'` | `specific_cols` | List or comma-separated string of column indices / ranges |
| `'random_count'` | `mix_ratio` | Exact `round(ratio × width)` columns, seeded shuffle |
| `'random'` | `mix_ratio` | Bernoulli random with probability `p = mix_ratio` |
| `'block_half'` | — | Left half = A, right half = B |
| `'single_col'` | — | Center column only |
| `'striped'` | `mix_ratio` | Stride `k = round(1 / ratio)` striped assignment |

### Analysis Functions

```python
from ca_column_mixer import compute_entropy, detect_periodicity, classify_automaton

matrix = ...  # numpy array shape (steps, width)
H   = compute_entropy(matrix)      # float, 0–3 bits
P   = detect_periodicity(matrix)   # int or None
cls = classify_automaton(H, P)     # 'Class I' / 'II' / 'III' / 'IV'
```

---

## Wolfram's 88 Fundamental Rules

The 88 rules used throughout this project are the canonical **equivalence-class representatives** from the full 256 ECA rules under reflection and complement symmetries:

```
0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
18, 19, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32, 33, 34,
35, 36, 37, 38, 40, 41, 42, 43, 44, 45, 46, 50, 51, 54,
56, 57, 58, 60, 62, 72, 73, 74, 76, 77, 78, 90, 94, 104,
105, 106, 108, 110, 122, 126, 128, 130, 132, 134, 136, 138, 140,
142, 146, 150, 152, 154, 156, 160, 162, 164, 168, 170, 172, 178,
184, 200, 204, 232
```

**Notable rules to experiment with:**

| Rule | Class | Character |
|---|---|---|
| **30** | III | Canonical chaos — Wolfram's random number generator rule |
| **90** | III | Perfect XOR / Pascal's triangle modulo 2 |
| **110** | IV | Turing-complete — can simulate arbitrary computation |
| **54** | IV | Complex localized glider structures |
| **108** | II | Clean periodic stripes — ideal stable "host" for doping |
| **184** | II | Traffic flow rule — conserves particle count |
| **0** | I | Everything collapses to 0 |
| **204** | II | Identity — copies input unchanged forever |

---

## Suggested Experiments

### Binary Mixer — Quick Start

1. **Default setup** (Rule 108 vs. Rule 30, Exact Count Random, 30%):
   See how periodic Rule 108 stripes get punctuated by chaotic Rule 30 columns.

2. **Single center column, Rule 30 in Rule 108**:
   Mode = Single Center Column. Watch a chaotic cone propagate outward — measures the "speed of information" in the lattice.

3. **Block split, Rule 110 in Rule 90**:
   Left half = Class III chaos (Rule 90), right half = Class IV computation (Rule 110). Observe the collision interface.

4. **Striped superlattice, Rule 90 in Rule 108, p = 0.1**:
   Every 10th column is chaotic. See if chaos "leaks" into periodic columns.

5. **Scale up to 10,000 × 10,000**:
   Use the minimap to navigate. Explore the deep bulk of a Class III run — self-similar structure appears at large scales.

### Doping Experiment — Suggested Progressions

1. **Class II → Class III transition** (default):
   Base = Rule 108 (II). Dopants = [Rule 30 (III), Rule 90 (III)]. Density = 20%.
   Watch entropy climb from ~2.6 (periodic) past 2.8 toward chaos as dopants accumulate.

2. **Introducing Class IV computation**:
   Base = Rule 90 (III). Dopant = Rule 110 (IV).
   At low density, watch whether Rule 110's localized structures survive in a chaotic background.

3. **Class I suppressor test**:
   Base = Rule 30 (III). Dopant = Rule 0 (I).
   Can a "dead zone" dopant kill chaotic propagation? Increase density gradually.

4. **Comparing mask modes at same density**:
   Run the same base + dopant combo with Random, Striped, and Block modes at d=30%.
   Observe how spatial arrangement (not just quantity) changes the emergent pattern.

5. **Weight experiments**:
   Two dopants: D1 = Rule 30, D2 = Rule 110. Try weights `[1, 1]` vs. `[9, 1]` vs. `[1, 9]`.
   See how column share allocation shifts entropy and class.

6. **Single active bit + doping**:
   Start with one centered bit. A pure Class II rule produces a symmetric cone. Add dopants and watch symmetry breaking.

---

## Repository Structure

```
sim multi class/
│
├── index.html               # ⚗️ Binary Rule Mixer — Tool 1
│                            #    3-canvas spacetime comparison + mask strip
│                            #    6 column modes, 4 initial configs
│                            #    GPU viewport, minimap, entropy + dominance metrics
│
├── doping.html              # 🧬 Multi-Class Doping Experiment — Tool 2
│                            #    Progressive accumulative doping across stages
│                            #    4 display modes: Strip / Stack / Selector / Side-by-Side
│                            #    Entropy progression chart with class coloring
│
├── style.css                # Shared dark-mode glassmorphism design system
│                            #    CSS custom properties, grid layouts, badges
│
├── js/
│   ├── wolfram88.js         # 88-rule array, class map, getRuleLookupTable()
│   │
│   ├── gl_engine.js         # WebGL2 GPU engine
│   │                        #   R8 texture upload, GLSL viewport shader
│   │                        #   powerPreference: high-performance
│   │                        #   2D Canvas fallback
│   │
│   ├── app.js               # Binary Mixer logic (~680 lines)
│   │                        #   Column mask generators (6 modes)
│   │                        #   Single + mixed-rule simulators
│   │                        #   Entropy, periodicity, dominance
│   │                        #   GPU/CPU rendering, minimap, export
│   │
│   └── doping_app.js        # Doping Experiment engine (~1025 lines)
│                            #   Multi-rule mask generator (3 modes, accumulative)
│                            #   Stage pipeline runner
│                            #   4 rendering modes (Strip, Stack, Selector, SBS)
│                            #   Entropy progression chart (canvas)
│                            #   Export
│
├── ca_column_mixer.py       # Python research toolkit
│                            #   numpy-based simulation (arbitrary scale)
│                            #   matplotlib side-by-side plots
│                            #   compare_patterns() for scripting
│                            #   Entropy, periodicity, classification functions
│
└── README.md                # This file
```

---

## Getting Started (30 seconds)

1. Clone or download the repository.
2. Open `index.html` in Chrome, Edge, or Firefox.
3. Default settings (Rule 108 vs. Rule 30, Exact Count Random 30%) produce results immediately.
4. To try the doping experiment, click **🧬 Multi-Class Doping** in the nav bar.

No server needed. No `npm install`. No Python environment required for the web tools.
