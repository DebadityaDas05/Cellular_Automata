/**
 * doping_app.js
 * Multi-Class Doping Experiment for Elementary Cellular Automata.
 *
 * A single base rule is progressively "doped" with rules from other classes.
 * Each stage k accumulates all dopants D1…Dk active simultaneously, each
 * competing for the doped column fraction according to user-specified weights.
 *
 * All stages share the same random initial row (seed-reproducible).
 */

(function () {
    'use strict';

    // ── Palette & Constants ───────────────────────────────────────────────────
    const DOPANT_COLORS = [
        '#f43f5e', // rose
        '#a855f7', // purple
        '#f97316', // orange
        '#22c55e', // green
        '#eab308', // yellow
        '#06b6d4', // cyan
        '#ec4899', // pink
        '#84cc16'  // lime
    ];

    const CLASS_COLORS = {
        'I':  '#64748b',
        'II': '#38bdf8',
        'III':'#f43f5e',
        'IV': '#a855f7',
        'Unknown': '#6b7280'
    };

    const BASE_COLOR_ON = '#38bdf8';
    const MIX_COLOR_ON  = '#a855f7';
    const COLOR_OFF     = '#0f172a';

    // ── State ─────────────────────────────────────────────────────────────────
    let baseRule    = 108;
    let dopantList  = []; // [{rule, weight, color}]
    let density     = 0.30;
    let maskMode    = 'random';
    let initMode    = 'random';
    let initDensity = 0.50;
    let seed        = 42;
    let width       = 240;
    let steps       = 180;
    let displayMode = 'strip';
    let selectedStage = 1;
    let stages      = [];    // computed stage data
    let sharedInitRow = null;

    // ── PRNG ──────────────────────────────────────────────────────────────────
    function prng(s) {
        let x = Math.sin(s + 1) * 10000;
        return x - Math.floor(x);
    }

    // ── Initial Row ───────────────────────────────────────────────────────────
    function generateInitialRow(w, mode, dens, s) {
        let row = new Uint8Array(w);
        if (mode === 'single') {
            row[Math.floor(w / 2)] = 1;
        } else if (mode === 'periodic') {
            for (let i = 0; i < w; i++) row[i] = (i % 4 < 2) ? 1 : 0;
        } else {
            let curr = s;
            for (let i = 0; i < w; i++) {
                row[i] = prng(curr++) < dens ? 1 : 0;
            }
        }
        return row;
    }

    // ── Multi-Rule Mask ───────────────────────────────────────────────────────
    // Returns Uint8Array where 0 = base rule, k+1 = dopant index k.
    //
    // Each dopant k gets its OWN density fraction (perDopantDens[k]) of columns.
    // Columns are assigned non-overlapping: dopant k takes from whichever columns
    // are still 'base' using its own seeded shuffle, so adding more dopants
    // progressively displaces more base-rule columns (accumulative doping).
    function generateMultiRuleMask(w, numDopants, perDopantDens, mode, s) {
        let mask = new Uint8Array(w); // all base (0) initially
        if (numDopants === 0) return mask;

        if (mode === 'random') {
            // For each dopant k, randomly pick columns that are still base.
            // Use a Fisher-Yates partial shuffle seeded differently per dopant.
            let available = Array.from({length: w}, (_, i) => i); // indices of base columns
            let filledCount = 0;

            for (let k = 0; k < numDopants; k++) {
                // Available free columns = all positions still 0 in mask
                let free = [];
                for (let i = 0; i < w; i++) { if (mask[i] === 0) free.push(i); }
                if (free.length === 0) break;

                let count = Math.min(free.length, Math.round(perDopantDens[k] * w));
                if (count <= 0) continue;

                // Seeded partial Fisher-Yates shuffle on free array (seed varies per dopant k)
                let curr = s + 3000 + k * 997;
                for (let i = free.length - 1; i > free.length - 1 - count; i--) {
                    let j = Math.floor(prng(curr++) * (i + 1));
                    let tmp = free[i]; free[i] = free[j]; free[j] = tmp;
                }
                // Assign the last `count` elements to dopant k+1
                for (let i = free.length - count; i < free.length; i++) {
                    mask[free[i]] = k + 1;
                }
            }

        } else if (mode === 'striped') {
            // Build a repeating pattern: [base × baseSlots, D1 × d1Slots, D2 × d2Slots, ...]
            // Each dopant's slot count is proportional to its perDopantDens
            let scale = 20;
            let pattern = [];
            let totalDoped = perDopantDens.reduce((a, b) => a + b, 0);
            let baseSlots = Math.max(1, Math.round((1 - Math.min(totalDoped, 0.95)) * scale));
            for (let b = 0; b < baseSlots; b++) pattern.push(0);
            for (let k = 0; k < numDopants; k++) {
                let slots = Math.max(1, Math.round(perDopantDens[k] * scale));
                for (let c = 0; c < slots; c++) pattern.push(k + 1);
            }
            for (let i = 0; i < w; i++) mask[i] = pattern[i % pattern.length];

        } else if (mode === 'block') {
            // Left block = base, then one block per dopant (proportional to perDopantDens)
            let pos = 0;
            let totalDoped = perDopantDens.reduce((a, b) => a + b, 0);
            let baseEnd = w - Math.round(Math.min(totalDoped, 0.95) * w);
            for (; pos < baseEnd; pos++) mask[pos] = 0;
            for (let k = 0; k < numDopants; k++) {
                let chunk = (k === numDopants - 1)
                    ? (w - pos)
                    : Math.round(perDopantDens[k] * w);
                chunk = Math.max(0, Math.min(chunk, w - pos));
                for (let c = 0; c < chunk; c++) mask[pos++] = k + 1;
            }
        }
        return mask;
    }

    // ── Simulation: Multi-Rule ────────────────────────────────────────────────
    function simulateMultiRuleMixed(row, st, baseRuleNum, activeDopants, mask) {
        let w = row.length;
        let mat = new Array(st);
        mat[0] = row;

        // Lookup tables: 0 = base, 1..N = dopants
        let tables = [window.Wolfram88.getRuleLookupTable(baseRuleNum)];
        for (let d of activeDopants) tables.push(window.Wolfram88.getRuleLookupTable(d));

        for (let t = 0; t < st - 1; t++) {
            let prev = mat[t];
            let next = new Uint8Array(w);
            for (let i = 0; i < w; i++) {
                let L = (i === 0)     ? prev[w - 1] : prev[i - 1];
                let C = prev[i];
                let R = (i === w - 1) ? prev[0]     : prev[i + 1];
                next[i] = tables[mask[i]][(L << 2) | (C << 1) | R];
            }
            mat[t + 1] = next;
        }
        return mat;
    }

    // ── Simulation: Single Rule ───────────────────────────────────────────────
    function simulateSingleRule(row, st, ruleNum) {
        let w = row.length;
        let mat = new Array(st);
        mat[0] = row;
        let table = window.Wolfram88.getRuleLookupTable(ruleNum);
        for (let t = 0; t < st - 1; t++) {
            let prev = mat[t];
            let next = new Uint8Array(w);
            for (let i = 0; i < w; i++) {
                let L = (i === 0)     ? prev[w - 1] : prev[i - 1];
                let C = prev[i];
                let R = (i === w - 1) ? prev[0]     : prev[i + 1];
                next[i] = table[(L << 2) | (C << 1) | R];
            }
            mat[t + 1] = next;
        }
        return mat;
    }

    // ── Metrics ───────────────────────────────────────────────────────────────
    function computeEntropy(matrix) {
        let st = matrix.length;
        let w  = matrix[0].length;
        let counts = new Array(8).fill(0);
        let total = 0;
        let startT = Math.floor(st / 2);
        for (let t = startT; t < st; t++) {
            let row = matrix[t];
            for (let i = 0; i < w; i++) {
                let L = (i === 0)     ? row[w - 1] : row[i - 1];
                let C = row[i];
                let R = (i === w - 1) ? row[0]     : row[i + 1];
                counts[(L << 2) | (C << 1) | R]++;
                total++;
            }
        }
        let ent = 0;
        for (let k = 0; k < 8; k++) {
            if (counts[k] > 0) {
                let p = counts[k] / total;
                ent -= p * Math.log2(p);
            }
        }
        return ent;
    }

    function detectPeriodicity(matrix) {
        let st = matrix.length;
        let w  = matrix[0].length;
        let tail = Math.max(0, st - 120);
        for (let p = 1; p <= 80; p++) {
            let ok = true;
            outer: for (let t = tail; t < st - p; t++) {
                let r1 = matrix[t], r2 = matrix[t + p];
                for (let i = 0; i < w; i++) {
                    if (r1[i] !== r2[i]) { ok = false; break outer; }
                }
            }
            if (ok) return p;
        }
        return null;
    }

    function classifyResult(entropy, period) {
        if (period !== null) {
            if (period === 1) return { cls: 'I',  text: 'Class I (Fixed)' };
            return               { cls: 'II', text: `Class II (P=${period})` };
        }
        if (entropy > 2.2)   return { cls: 'III', text: 'Class III (Chaotic)' };
        return                       { cls: 'IV',  text: 'Class IV (Complex)' };
    }

    // ── Canvas Rendering ──────────────────────────────────────────────────────
    function parseColor(hex) {
        if (hex.startsWith('#')) hex = hex.slice(1);
        if (hex.length === 3) hex = hex.split('').map(c => c + c).join('');
        let n = parseInt(hex, 16);
        return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }

    function renderMatrixToCanvas(canvas, matrix, colorOn, colorOff) {
        let ctx = canvas.getContext('2d');
        let st = matrix.length;
        let w  = matrix[0].length;
        canvas.width  = w;
        canvas.height = st;
        let img  = ctx.createImageData(w, st);
        let data = img.data;
        let c1 = parseColor(colorOn), c0 = parseColor(colorOff);
        let ptr = 0;
        for (let t = 0; t < st; t++) {
            let row = matrix[t];
            for (let x = 0; x < w; x++) {
                let c = row[x] ? c1 : c0;
                data[ptr] = c[0]; data[ptr+1] = c[1]; data[ptr+2] = c[2]; data[ptr+3] = 255;
                ptr += 4;
            }
        }
        ctx.putImageData(img, 0, 0);
    }

    function renderMultiMaskToCanvas(canvas, mask, maskH, activeDopantColors) {
        let ctx = canvas.getContext('2d');
        let w = mask.length;
        canvas.width  = w;
        canvas.height = maskH;
        let img  = ctx.createImageData(w, maskH);
        let data = img.data;

        // Index 0 = base blue, 1..N = dopant colors
        let palette = [parseColor('#38bdf8')];
        for (let c of activeDopantColors) palette.push(parseColor(c));

        for (let y = 0; y < maskH; y++) {
            for (let x = 0; x < w; x++) {
                let idx = mask[x];
                let c = palette[Math.min(idx, palette.length - 1)];
                let ptr = (y * w + x) * 4;
                data[ptr] = c[0]; data[ptr+1] = c[1]; data[ptr+2] = c[2]; data[ptr+3] = 255;
            }
        }
        ctx.putImageData(img, 0, 0);
    }

    // ── Core Simulation Runner ────────────────────────────────────────────────
    function runSimulation() {
        readUI();

        // Show loading overlay
        let overlay = document.getElementById('loading-overlay');
        if (overlay) overlay.style.display = 'flex';

        // Defer to allow repaint before heavy work
        setTimeout(() => {
            sharedInitRow = generateInitialRow(width, initMode, initDensity, seed);

            stages = [];

            // Stage 0 — base rule only, all-zero mask
            {
                let mat = simulateSingleRule(sharedInitRow, steps, baseRule);
                let ent = computeEntropy(mat);
                let per = detectPeriodicity(mat);
                let clf = classifyResult(ent, per);
                stages.push({
                    stageIdx: 0,
                    label: 'Stage 0',
                    subtitle: `Base Rule ${baseRule} only`,
                    activeDopants: [],
                    normWeights: [],
                    activeDopantColors: [],
                    mask: new Uint8Array(width), // all base
                    matrix: mat,
                    entropy: ent,
                    period: per,
                    clf
                });
            }

            // Stages 1..N — accumulate dopants.
            // Each dopant k brings its own `density` fraction of additional columns.
            // perDopantDens[k] = density for dopant k (all equal = `density` slider value).
            // The mask assigns non-overlapping column sets so doping ACCUMULATES:
            //   Stage 1:  density   columns → D1,  rest → Base
            //   Stage 2:  density   columns → D1,  density columns → D2, rest → Base
            //   Stage 3:  density×3 total doped, etc.
            for (let k = 0; k < dopantList.length; k++) {
                let activeDopants    = dopantList.slice(0, k + 1).map(d => d.rule);
                let activeColors     = dopantList.slice(0, k + 1).map(d => d.color);

                // Per-dopant density array — each dopant gets the global density value
                // Weight slider adjusts their relative share when competing for columns
                let rawWeights = dopantList.slice(0, k + 1).map(d => d.weight);
                let totalW     = rawWeights.reduce((a, b) => a + b, 0) || 1;
                let normW      = rawWeights.map(w => w / totalW);

                // Each active dopant gets density * its normalized weight of columns.
                // This means total doped = density * (k+1) * ... but we use raw weight
                // allocation so each dopant's SHARE = density * normW[j].
                // However for the accumulative model, each NEW dopant adds `density`
                // worth of columns on top — so perDopantDens[j] = density * normW_relative.
                // Simplest correct model: each dopant gets `density` columns EACH
                // (weight adjusts relative share WITHIN that dopant's allocation).
                // Total doped at stage k = min((k+1)*density, ~0.95).
                let perDopantDens = normW.map(nw => nw * density * (k + 1));

                let mask = generateMultiRuleMask(width, activeDopants.length, perDopantDens, maskMode, seed);
                let mat  = simulateMultiRuleMixed(sharedInitRow, steps, baseRule, activeDopants, mask);
                let ent  = computeEntropy(mat);
                let per  = detectPeriodicity(mat);
                let clf  = classifyResult(ent, per);

                // Count actual doped columns for display
                let dopedCount = mask.filter ? Array.from(mask).filter(v => v > 0).length : 0;
                let newRule = dopantList[k].rule;

                stages.push({
                    stageIdx: k + 1,
                    label: `Stage ${k + 1}`,
                    subtitle: `+Rule ${newRule}` + (k > 0 ? ` (+${k} prev)` : ''),
                    dopedFraction: dopedCount / width,
                    activeDopants,
                    normWeights: normW,
                    activeDopantColors: activeColors,
                    mask,
                    matrix: mat,
                    entropy: ent,
                    period: per,
                    clf
                });
            }

            if (overlay) overlay.style.display = 'none';

            // Clamp selectedStage
            if (selectedStage >= stages.length) selectedStage = stages.length - 1;
            if (selectedStage < 0) selectedStage = 0;

            renderAll();
            updateStageSliderMax();
        }, 20);
    }

    // ── Stage Slider (selector/SBS) ───────────────────────────────────────────
    function updateStageSliderMax() {
        let maxIdx = Math.max(1, stages.length - 1);
        ['stage-slider', 'sbs-slider'].forEach(id => {
            let el = document.getElementById(id);
            if (el) {
                el.max = maxIdx;
                el.value = Math.min(selectedStage, maxIdx);
            }
        });
    }

    // ── Display Rendering ─────────────────────────────────────────────────────
    function renderAll() {
        let vizArea = document.getElementById('viz-area');
        if (!vizArea) return;
        vizArea.innerHTML = '';

        if      (displayMode === 'strip')     renderStrip(vizArea);
        else if (displayMode === 'stack')     renderStack(vizArea);
        else if (displayMode === 'selector')  renderSelector(vizArea);
        else if (displayMode === 'sidebyside') renderSideBySide(vizArea);

        // Entropy chart always renders
        drawEntropyChart();
    }

    // Helper: build the DOM for a stage card used in strip/stack modes
    function buildStageCard(stage, domIdSuffix, maskH) {
        let clsColor = CLASS_COLORS[stage.clf.cls] || '#6b7280';
        let card = document.createElement('div');
        card.className = 'stage-card';

        let chipHtml = stage.activeDopantColors.map(c =>
            `<span class="dopant-chip" style="background:${c}"></span>`
        ).join('');

        // Show doped fraction if available
        let dopedPct = stage.dopedFraction != null
            ? `<span style="font-size:0.65rem;color:#64748b;margin-left:4px;">(${Math.round(stage.dopedFraction * 100)}% doped)</span>`
            : '';

        card.innerHTML = `
            <div class="sc-header">
                <span class="sc-stage-num">${stage.label}</span>
                <span class="sc-cls-badge" style="background:${clsColor}22;color:${clsColor};border:1px solid ${clsColor}44;">${stage.clf.text}</span>
            </div>
            <div class="sc-subtitle">${stage.subtitle} ${chipHtml} ${dopedPct}</div>
            <div class="sc-mask-label">Column Mask</div>
            <canvas class="sc-mask"   id="m-mask-${domIdSuffix}"></canvas>
            <canvas class="sc-matrix" id="m-mat-${domIdSuffix}"></canvas>
            <div class="sc-metrics">
                <div class="sc-metric">
                    <span class="scm-label">H (entropy)</span>
                    <span class="scm-val" style="color:${clsColor}">${stage.entropy.toFixed(3)}</span>
                </div>
                <div class="sc-metric">
                    <span class="scm-label">Period</span>
                    <span class="scm-val">${stage.period ? `P=${stage.period}` : '—'}</span>
                </div>
            </div>
        `;
        return card;
    }

    function flushCanvases(suffix, stage, maskH) {
        requestAnimationFrame(() => {
            let maskC = document.getElementById(`m-mask-${suffix}`);
            let matC  = document.getElementById(`m-mat-${suffix}`);
            if (maskC) renderMultiMaskToCanvas(maskC, stage.mask, maskH, stage.activeDopantColors);
            if (matC)  renderMatrixToCanvas(matC, stage.matrix,
                           stage.stageIdx === 0 ? BASE_COLOR_ON : MIX_COLOR_ON, COLOR_OFF);
        });
    }

    // ── Strip Mode ────────────────────────────────────────────────────────────
    function renderStrip(container) {
        let strip = document.createElement('div');
        strip.className = 'strip-scroll';
        for (let i = 0; i < stages.length; i++) {
            let card = buildStageCard(stages[i], `s${i}`, 16);
            strip.appendChild(card);
        }
        container.appendChild(strip);
        for (let i = 0; i < stages.length; i++) flushCanvases(`s${i}`, stages[i], 16);
    }

    // ── Stack Mode ────────────────────────────────────────────────────────────
    function renderStack(container) {
        let stack = document.createElement('div');
        stack.className = 'stack-container';

        for (let i = 0; i < stages.length; i++) {
            let stage = stages[i];
            let clsColor = CLASS_COLORS[stage.clf.cls] || '#6b7280';
            let row = document.createElement('div');
            row.className = 'stack-row';
            let chipHtml = stage.activeDopantColors.map(c =>
                `<span class="dopant-chip" style="background:${c}"></span>`
            ).join('');

            row.innerHTML = `
                <div class="sr-info">
                    <div class="sc-stage-num">${stage.label}</div>
                    <div class="sr-subtitle">${stage.subtitle} ${chipHtml}</div>
                    <span class="sc-cls-badge" style="margin-top:8px;display:inline-block;background:${clsColor}22;color:${clsColor};border:1px solid ${clsColor}44;">${stage.clf.text}</span>
                    <div class="sr-entropy-label">Entropy</div>
                    <div class="sr-entropy-val" style="color:${clsColor}">${stage.entropy.toFixed(3)}</div>
                    <div class="sr-period">${stage.period ? `Period P=${stage.period}` : 'Aperiodic'}</div>
                    <div class="sr-mask-label">Mask</div>
                    <canvas id="m-mask-st${i}" style="width:100%;height:10px;display:block;image-rendering:pixelated;border-radius:3px;"></canvas>
                </div>
                <div class="sr-canvas">
                    <canvas id="m-mat-st${i}" style="width:100%;display:block;image-rendering:pixelated;border-radius:6px;border:1px solid rgba(255,255,255,0.08);"></canvas>
                </div>
            `;
            stack.appendChild(row);
        }
        container.appendChild(stack);

        for (let i = 0; i < stages.length; i++) {
            requestAnimationFrame(() => {
                let maskC = document.getElementById(`m-mask-st${i}`);
                let matC  = document.getElementById(`m-mat-st${i}`);
                if (maskC) renderMultiMaskToCanvas(maskC, stages[i].mask, 10, stages[i].activeDopantColors);
                if (matC)  renderMatrixToCanvas(matC, stages[i].matrix,
                               stages[i].stageIdx === 0 ? BASE_COLOR_ON : MIX_COLOR_ON, COLOR_OFF);
            });
        }
    }

    // ── Selector Mode ─────────────────────────────────────────────────────────
    function renderSelector(container) {
        if (!stages.length) return;
        let s = stages[Math.min(selectedStage, stages.length - 1)];
        let clsColor = CLASS_COLORS[s.clf.cls] || '#6b7280';
        let chipHtml = s.activeDopantColors.map(c =>
            `<span class="dopant-chip" style="background:${c}"></span>`
        ).join('');

        let div = document.createElement('div');
        div.className = 'selector-view';
        div.innerHTML = `
            <div class="sel-header">
                <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
                    <span class="sc-stage-num" style="font-size:1.2rem;">${s.label}</span>
                    <span class="sc-cls-badge" style="background:${clsColor}22;color:${clsColor};border:1px solid ${clsColor}44;">${s.clf.text}</span>
                    ${chipHtml}
                </div>
                <div class="sc-subtitle" style="margin-top:4px">${s.subtitle}</div>
            </div>
            <div class="sel-mask-label">Column Mask</div>
            <canvas id="m-mask-sel" style="width:100%;height:14px;display:block;margin-bottom:8px;image-rendering:pixelated;border-radius:4px;"></canvas>
            <canvas id="m-mat-sel" style="max-width:100%;display:block;image-rendering:pixelated;border-radius:8px;border:1px solid rgba(255,255,255,0.08);"></canvas>
            <div class="sel-controls">
                <div class="sel-stage-labels">
                    ${stages.map((st, i) => `
                        <button class="ssl-btn ${i === selectedStage ? 'active' : ''}" data-idx="${i}"
                            title="${st.label}: ${st.subtitle}">
                            S${i}
                        </button>`).join('')}
                </div>
                <input type="range" id="stage-slider" min="0" max="${stages.length - 1}" value="${selectedStage}">
                <div class="sel-stage-info">
                    Viewing Stage <strong>${selectedStage}</strong> of <strong>${stages.length - 1}</strong> &nbsp;|&nbsp;
                    Entropy: <strong style="color:${clsColor}">${s.entropy.toFixed(3)} bits</strong> &nbsp;|&nbsp;
                    ${s.period ? `Period: <strong>P=${s.period}</strong>` : 'Aperiodic'}
                    &nbsp;|&nbsp; Active Dopants: <strong>${s.activeDopants.length}</strong>
                </div>
            </div>
            <div class="sel-metrics">
                ${makeMetricItem('Entropy', s.entropy.toFixed(3) + ' bits', clsColor)}
                ${makeMetricItem('Class', s.clf.text, clsColor)}
                ${makeMetricItem('Period', s.period ? `P=${s.period}` : 'Aperiodic', null)}
                ${makeMetricItem('Active Dopants', s.activeDopants.length, null)}
                ${makeMetricItem('Active Rules', s.activeDopants.join(', ') || `Base ${baseRule} only`, null)}
            </div>
        `;
        container.appendChild(div);

        // Events
        div.querySelector('#stage-slider')?.addEventListener('input', e => {
            selectedStage = parseInt(e.target.value, 10);
            renderAll();
        });
        div.querySelectorAll('.ssl-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                selectedStage = parseInt(btn.dataset.idx, 10);
                renderAll();
            });
        });

        requestAnimationFrame(() => {
            let maskC = document.getElementById('m-mask-sel');
            let matC  = document.getElementById('m-mat-sel');
            if (maskC) renderMultiMaskToCanvas(maskC, s.mask, 14, s.activeDopantColors);
            if (matC)  renderMatrixToCanvas(matC, s.matrix,
                           s.stageIdx === 0 ? BASE_COLOR_ON : MIX_COLOR_ON, COLOR_OFF);
        });
    }

    // ── Side-By-Side Mode ─────────────────────────────────────────────────────
    function renderSideBySide(container) {
        if (!stages.length) return;
        let compIdx = Math.max(1, Math.min(selectedStage, stages.length - 1));
        if (stages.length < 2) compIdx = 0;

        let base = stages[0];
        let comp = stages[compIdx];
        let clsB = CLASS_COLORS[base.clf.cls] || '#6b7280';
        let clsC = CLASS_COLORS[comp.clf.cls] || '#6b7280';
        let chipHtml = comp.activeDopantColors.map(c =>
            `<span class="dopant-chip" style="background:${c}"></span>`
        ).join('');

        let div = document.createElement('div');
        div.className = 'sbs-view';
        div.innerHTML = `
            <div class="sbs-panel">
                <div class="sbs-panel-hdr">
                    <span class="sc-stage-num">Stage 0 — Base</span>
                    <span class="sc-cls-badge" style="background:${clsB}22;color:${clsB};border:1px solid ${clsB}44;">${base.clf.text}</span>
                </div>
                <div class="sc-subtitle">Rule ${baseRule} only</div>
                <div class="sc-mask-label">Mask (all base)</div>
                <canvas id="m-mask-sbs0" style="width:100%;height:12px;display:block;margin-bottom:6px;image-rendering:pixelated;border-radius:3px;"></canvas>
                <canvas id="m-mat-sbs0"  style="width:100%;display:block;image-rendering:pixelated;border-radius:6px;border:1px solid rgba(255,255,255,0.08);"></canvas>
                <div class="sbs-metrics">
                    ${makeMetricItem('Entropy', base.entropy.toFixed(3), clsB)}
                    ${makeMetricItem('Class', base.clf.text, clsB)}
                </div>
            </div>

            <div class="sbs-divider">
                <div class="sbs-arrow-wrap">
                    <div class="sbs-arrow">→</div>
                    ${stages.length > 1 ? `
                    <div class="sbs-vslider-wrap">
                        <span class="sbs-stage-lbl">S${compIdx}</span>
                        <input type="range" id="sbs-slider" min="1" max="${stages.length - 1}" value="${compIdx}"
                            class="sbs-vslider">
                        <span class="sbs-stage-lbl-sm">Stage</span>
                    </div>` : ''}
                </div>
            </div>

            <div class="sbs-panel">
                <div class="sbs-panel-hdr">
                    <span class="sc-stage-num">${comp.label}</span>
                    <span class="sc-cls-badge" style="background:${clsC}22;color:${clsC};border:1px solid ${clsC}44;">${comp.clf.text}</span>
                </div>
                <div class="sc-subtitle">${comp.subtitle} ${chipHtml}</div>
                <div class="sc-mask-label">Column Mask</div>
                <canvas id="m-mask-sbs1" style="width:100%;height:12px;display:block;margin-bottom:6px;image-rendering:pixelated;border-radius:3px;"></canvas>
                <canvas id="m-mat-sbs1"  style="width:100%;display:block;image-rendering:pixelated;border-radius:6px;border:1px solid rgba(255,255,255,0.08);"></canvas>
                <div class="sbs-metrics">
                    ${makeMetricItem('Entropy', comp.entropy.toFixed(3), clsC)}
                    ${makeMetricItem('Class', comp.clf.text, clsC)}
                </div>
                <div class="sbs-delta">
                    Δ Entropy: <strong style="color:${comp.entropy >= base.entropy ? '#22c55e' : '#f43f5e'}">
                        ${comp.entropy >= base.entropy ? '+' : ''}${(comp.entropy - base.entropy).toFixed(3)}
                    </strong>
                </div>
            </div>
        `;
        container.appendChild(div);

        div.querySelector('#sbs-slider')?.addEventListener('input', e => {
            selectedStage = parseInt(e.target.value, 10);
            renderAll();
        });

        requestAnimationFrame(() => {
            let maskC0 = document.getElementById('m-mask-sbs0');
            let matC0  = document.getElementById('m-mat-sbs0');
            let maskC1 = document.getElementById('m-mask-sbs1');
            let matC1  = document.getElementById('m-mat-sbs1');
            if (maskC0) renderMultiMaskToCanvas(maskC0, base.mask, 12, base.activeDopantColors);
            if (matC0)  renderMatrixToCanvas(matC0, base.matrix, BASE_COLOR_ON, COLOR_OFF);
            if (maskC1) renderMultiMaskToCanvas(maskC1, comp.mask, 12, comp.activeDopantColors);
            if (matC1)  renderMatrixToCanvas(matC1, comp.matrix, MIX_COLOR_ON, COLOR_OFF);
        });
    }

    function makeMetricItem(label, val, color) {
        return `
            <div class="sel-metric-item">
                <div class="smi-label">${label}</div>
                <div class="smi-val" ${color ? `style="color:${color}"` : ''}>${val}</div>
            </div>`;
    }

    // ── Entropy Progression Chart ─────────────────────────────────────────────
    function drawEntropyChart() {
        let canvas = document.getElementById('entropy-chart');
        if (!canvas || !stages.length) return;

        let W = canvas.parentElement?.clientWidth || 800;
        let H = 220;
        canvas.width  = Math.max(W, 300);
        canvas.height = H;

        let ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, canvas.width, H);
        ctx.fillStyle = 'rgba(9, 13, 22, 0.9)';
        ctx.fillRect(0, 0, canvas.width, H);

        let padL = 52, padR = 24, padT = 24, padB = 50;
        let cW = canvas.width - padL - padR;
        let cH = H - padT - padB;
        let maxEnt = 3.0;
        let n = stages.length;

        // Grid lines & Y-axis
        ctx.font = '10px Inter, system-ui, sans-serif';
        for (let e = 0; e <= 3; e++) {
            let y = padT + cH - (e / maxEnt) * cH;
            ctx.strokeStyle = e === 0 ? 'rgba(255,255,255,0.15)' : 'rgba(255,255,255,0.06)';
            ctx.lineWidth = e === 0 ? 1.5 : 1;
            ctx.beginPath();
            ctx.moveTo(padL, y);
            ctx.lineTo(padL + cW, y);
            ctx.stroke();
            ctx.fillStyle = '#475569';
            ctx.textAlign = 'right';
            ctx.fillText(e.toFixed(1), padL - 6, y + 4);
        }

        // Y-axis label
        ctx.save();
        ctx.translate(13, H / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillStyle = '#64748b';
        ctx.font = '10px Inter, system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText('Entropy H (bits)', 0, 0);
        ctx.restore();

        // Bars
        let barSpacing = cW / n;
        let barW = Math.min(50, barSpacing * 0.6);

        for (let i = 0; i < n; i++) {
            let s = stages[i];
            let clsColor = CLASS_COLORS[s.clf.cls] || '#6b7280';
            let cx  = padL + i * barSpacing + barSpacing / 2;
            let bX  = cx - barW / 2;
            let bH  = (s.entropy / maxEnt) * cH;
            let bY  = padT + cH - bH;

            // Glow shadow
            ctx.shadowColor = clsColor;
            ctx.shadowBlur  = 8;

            // Bar fill
            let grad = ctx.createLinearGradient(bX, bY, bX, bY + bH);
            grad.addColorStop(0, clsColor);
            grad.addColorStop(1, clsColor + '33');
            ctx.fillStyle = grad;
            ctx.fillRect(bX, bY, barW, bH);

            ctx.shadowBlur = 0;

            // Bar outline
            ctx.strokeStyle = clsColor + 'aa';
            ctx.lineWidth = 1;
            ctx.strokeRect(bX, bY, barW, bH);

            // Entropy label above bar
            ctx.fillStyle = clsColor;
            ctx.font = 'bold 9px Inter, system-ui, sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText(s.entropy.toFixed(2), cx, bY - 5);

            // Stage label below
            ctx.fillStyle = '#94a3b8';
            ctx.font = '9px Inter, system-ui, sans-serif';
            ctx.fillText(`S${i}`, cx, padT + cH + 14);

            // Class label
            ctx.fillStyle = clsColor;
            ctx.font = 'bold 8px Inter, system-ui, sans-serif';
            ctx.fillText(`C${s.clf.cls}`, cx, padT + cH + 26);

            // Dopant count
            if (s.activeDopants.length > 0) {
                ctx.fillStyle = '#475569';
                ctx.font = '8px Inter, system-ui, sans-serif';
                ctx.fillText(`+${s.activeDopants.length}d`, cx, padT + cH + 38);
            }
        }

        // Trend line
        if (n > 1) {
            ctx.beginPath();
            ctx.strokeStyle = 'rgba(168, 85, 247, 0.45)';
            ctx.lineWidth = 2;
            ctx.setLineDash([5, 5]);
            for (let i = 0; i < n; i++) {
                let cx = padL + i * barSpacing + barSpacing / 2;
                let cy = padT + cH - (stages[i].entropy / maxEnt) * cH;
                i === 0 ? ctx.moveTo(cx, cy) : ctx.lineTo(cx, cy);
            }
            ctx.stroke();
            ctx.setLineDash([]);

            // Dots on trend line
            for (let i = 0; i < n; i++) {
                let cx = padL + i * barSpacing + barSpacing / 2;
                let cy = padT + cH - (stages[i].entropy / maxEnt) * cH;
                let clsColor = CLASS_COLORS[stages[i].clf.cls] || '#6b7280';
                ctx.shadowColor = clsColor;
                ctx.shadowBlur  = 6;
                ctx.beginPath();
                ctx.arc(cx, cy, 4, 0, Math.PI * 2);
                ctx.fillStyle = clsColor;
                ctx.fill();
                ctx.shadowBlur = 0;
                ctx.strokeStyle = '#fff';
                ctx.lineWidth = 1.5;
                ctx.stroke();
            }
        }
    }

    // ── Read UI State ─────────────────────────────────────────────────────────
    function readUI() {
        let el = id => document.getElementById(id);

        let selBase = el('sel-base-rule');
        if (selBase) baseRule = parseInt(selBase.value, 10) || 108;

        let slDens = el('slider-density');
        if (slDens) density = parseFloat(slDens.value) || 0.3;

        let selMask = el('sel-mask-mode');
        if (selMask) maskMode = selMask.value;

        let selInit = el('sel-init-mode');
        if (selInit) initMode = selInit.value;

        let slInitDens = el('slider-init-density');
        if (slInitDens) initDensity = parseFloat(slInitDens.value) || 0.5;

        let inpSeed = el('input-seed');
        if (inpSeed) seed = parseInt(inpSeed.value, 10) || 42;

        let selScale = el('sel-grid-scale');
        if (selScale) {
            let sv = selScale.value;
            if (sv === '1000x1000') { width = 1000; steps = 1000; }
            else                    { width = 240;  steps = 180;  }
        }

        // Read dopants from live rows
        dopantList = [];
        document.querySelectorAll('.dopant-row').forEach((row, idx) => {
            let sel = row.querySelector('.dr-rule-sel');
            let inp = row.querySelector('.dr-weight-inp');
            if (sel) {
                let rule   = parseInt(sel.value, 10);
                let weight = Math.max(0.01, parseFloat(inp?.value) || 1.0);
                dopantList.push({ rule, weight, color: DOPANT_COLORS[idx % DOPANT_COLORS.length] });
            }
        });
    }

    // ── Dopant List Management ────────────────────────────────────────────────
    function addDopantRow(rule, weight) {
        let list = el('dopant-list');
        if (!list) return;
        let idx = list.querySelectorAll('.dopant-row').length;
        if (idx >= 8) { alert('Maximum 8 dopants allowed.'); return; }

        let color = DOPANT_COLORS[idx % DOPANT_COLORS.length];
        let rules = window.Wolfram88.RULES;

        let row = document.createElement('div');
        row.className = 'dopant-row';
        row.innerHTML = `
            <div class="dr-color-chip" style="background:${color};flex-shrink:0;"></div>
            <select class="dr-rule-sel">
                ${rules.map(r => `<option value="${r}" ${r === rule ? 'selected' : ''}>Rule ${r} (C${window.Wolfram88.CLASSES[r] || '?'})</option>`).join('')}
            </select>
            <div class="dr-weight-group">
                <span class="dr-w-label">w</span>
                <input type="number" class="dr-weight-inp" value="${(weight||1).toFixed(1)}" min="0.1" max="10" step="0.1">
            </div>
            <button class="dr-remove" title="Remove dopant">✕</button>
        `;
        row.querySelector('.dr-remove').addEventListener('click', () => {
            row.remove();
            refreshDopantChipColors();
        });
        list.appendChild(row);
    }

    function refreshDopantChipColors() {
        document.querySelectorAll('.dopant-row').forEach((row, idx) => {
            let chip = row.querySelector('.dr-color-chip');
            if (chip) chip.style.background = DOPANT_COLORS[idx % DOPANT_COLORS.length];
        });
    }

    // ── Display Mode Tabs ─────────────────────────────────────────────────────
    function setDisplayMode(mode) {
        displayMode = mode;
        document.querySelectorAll('.view-tab').forEach(btn => {
            btn.classList.toggle('active', btn.dataset.mode === mode);
        });
        if (stages.length > 0) renderAll();
    }

    // ── Export All Stages ─────────────────────────────────────────────────────
    function exportAllStages() {
        if (!stages.length) return;
        let margin = 10;
        let labelH = 36;
        let totalW = stages.length * (width + margin) + margin;
        let totalH = steps + labelH + margin * 2;

        let comp = document.createElement('canvas');
        comp.width  = totalW;
        comp.height = totalH;
        let ctx = comp.getContext('2d');
        ctx.fillStyle = '#090d16';
        ctx.fillRect(0, 0, totalW, totalH);

        stages.forEach((s, i) => {
            let tmp = document.createElement('canvas');
            renderMatrixToCanvas(tmp, s.matrix, s.stageIdx === 0 ? BASE_COLOR_ON : MIX_COLOR_ON, COLOR_OFF);
            let x = margin + i * (width + margin);
            ctx.drawImage(tmp, x, labelH);

            let clsColor = CLASS_COLORS[s.clf.cls] || '#aaaaaa';
            ctx.fillStyle = '#94a3b8';
            ctx.font = '11px sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText(s.label, x + width / 2, 14);
            ctx.fillStyle = clsColor;
            ctx.font = 'bold 9px sans-serif';
            ctx.fillText(`H=${s.entropy.toFixed(2)} ${s.clf.text}`, x + width / 2, 28);
        });

        let link = document.createElement('a');
        link.download = `ca_doping_Base${baseRule}_${stages.length}stages.png`;
        link.href = comp.toDataURL('image/png');
        link.click();
    }

    // ── Helpers ───────────────────────────────────────────────────────────────
    function el(id) { return document.getElementById(id); }

    function bindSliderDisplay(sliderId, displayId, fmt) {
        let sl = el(sliderId);
        let tx = el(displayId);
        if (!sl || !tx) return;
        sl.addEventListener('input', () => { tx.textContent = fmt(parseFloat(sl.value)); });
        tx.textContent = fmt(parseFloat(sl.value));
    }

    // ── Init ──────────────────────────────────────────────────────────────────
    function initUI() {
        // Populate base rule select
        let selBase = el('sel-base-rule');
        if (selBase) {
            window.Wolfram88.RULES.forEach(r => {
                let cls = window.Wolfram88.CLASSES[r] || '?';
                let opt = document.createElement('option');
                opt.value = r;
                opt.textContent = `Rule ${r} (Class ${cls})`;
                if (r === baseRule) opt.selected = true;
                selBase.appendChild(opt);
            });
        }

        // Default dopants
        addDopantRow(30,  1.0);
        addDopantRow(110, 1.0);
        addDopantRow(90,  1.0);

        // Add dopant button
        el('btn-add-dopant')?.addEventListener('click', () => {
            let rules = window.Wolfram88.RULES;
            let r = rules[Math.floor(Math.random() * rules.length)];
            addDopantRow(r, 1.0);
        });

        // Slider displays
        bindSliderDisplay('slider-density',      'txt-density-val',      v => Math.round(v * 100) + '%');
        bindSliderDisplay('slider-init-density', 'txt-init-density-val', v => Math.round(v * 100) + '%');
        // Keep the inline description pct in sync too
        let slDens = el('slider-density');
        let txtDensPct = el('txt-density-pct');
        if (slDens && txtDensPct) {
            slDens.addEventListener('input', () => { txtDensPct.textContent = Math.round(parseFloat(slDens.value) * 100) + '%'; });
        }

        // Randomize seed
        el('btn-randomize-seed')?.addEventListener('click', () => {
            let inp = el('input-seed');
            if (inp) inp.value = Math.floor(Math.random() * 900000) + 100000;
        });

        // View mode tabs
        document.querySelectorAll('.view-tab').forEach(btn => {
            btn.addEventListener('click', () => setDisplayMode(btn.dataset.mode));
        });

        // Run
        el('btn-run')?.addEventListener('click', runSimulation);

        // Export
        el('btn-export')?.addEventListener('click', exportAllStages);

        // Resize → redraw chart
        let chartCanvas = el('entropy-chart');
        if (chartCanvas && window.ResizeObserver) {
            new ResizeObserver(() => drawEntropyChart()).observe(chartCanvas.parentElement);
        }

        // Initial run
        runSimulation();
    }

    if (document.readyState === 'complete' || document.readyState === 'interactive') {
        initUI();
    } else {
        document.addEventListener('DOMContentLoaded', initUI);
    }
})();
