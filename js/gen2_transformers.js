/*
 * Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
 * Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
 * SPDX-License-Identifier: LicenseRef-EASL-1.0
 * https://eabhisoft.github.io/eAbhiSoft/license.html
 */

/* ==========================================================================
   Generation II — The Transformer Revolution (Modules 05–07)
     ai-05: Attention Is All You Need — Self-Attention & Multi-Head Visualized
     ai-06: Positional Encoding & RoPE (3D Rotary Position Embeddings)
     ai-07: Autoregressive Decoding, Temperature, Top-p & KV-Cache (MHA/GQA/MLA)
   ========================================================================== */
(() => {
  const C = AILab.COLORS;

  /* ------------------------------------------------------------------------
     AI 05 — ATTENTION IS ALL YOU NEED (Scaled Dot-Product & Multi-Head)
     ------------------------------------------------------------------------ */
  const SENTENCE = ['The', 'animal', "didn't", 'cross', 'the', 'street', 'because', 'it', 'was', 'tired'];
  // Pre-crafted realistic Q·K logit profiles per specialized attention head
  const HEAD_PROFILES = {
    coref: {
      name: 'Head 1 · Coreference ("it" → "animal")',
      // Logits when querying index qIdx across all keys
      logits: (q) => SENTENCE.map((_, k) => {
        if (q === 7) return [0.2, 4.4, 0.3, 0.5, 0.1, 1.4, 0.4, 1.2, 0.5, 2.3][k]; // "it" attends strongly to "animal" & "tired"!
        if (q === 9) return [0.1, 3.8, 0.4, 0.8, 0.1, 0.6, 0.7, 3.2, 1.1, 1.4][k]; // "tired" -> "animal", "it"
        if (q === 3) return [0.3, 3.1, 2.4, 1.2, 0.4, 3.6, 0.5, 0.4, 0.2, 0.3][k]; // "cross" -> "street", "animal"
        return Math.exp(-Math.abs(q - k) * 0.55) * 2.6 + (k === 1 ? 1.2 : 0);
      }),
    },
    syntax: {
      name: 'Head 2 · Verb–Object Syntax',
      logits: (q) => SENTENCE.map((_, k) => {
        if (q === 7) return [0.3, 1.4, 0.5, 1.1, 0.4, 1.2, 2.8, 1.5, 3.6, 1.8][k];
        if (q === 3) return [0.2, 2.6, 3.8, 1.5, 1.1, 4.2, 0.3, 0.2, 0.1, 0.1][k];
        if (q === 9) return [0.1, 0.9, 0.2, 0.3, 0.1, 0.2, 1.2, 2.1, 4.1, 1.4][k];
        return Math.exp(-Math.abs(q - k - 1) * 0.7) * 3.1;
      }),
    },
    local: {
      name: 'Head 3 · Local Positional Context',
      logits: (q) => SENTENCE.map((_, k) => 3.6 * Math.exp(-Math.pow((q - k) / 1.4, 2))),
    },
  };

  AILab.register({
    id: 'ai-05', num: 5, gen: 2, era: '2017 — Landmark',
    title: 'Attention Is All You Need — Self-Attention Visualized',
    keywords: 'attention is all you need transformer query key value softmax multi head scaled dot product',
    simTitle: 'Interactive Self-Attention Routing: Q · Kᵀ / √dₖ → Dynamic Context Mixing',
    graphTitle: 'Attention Matrix Heatmap (Rows=Queries, Cols=Keys) & √dₖ Scaling',
    equation: 'Attention(Q, K, V) = softmax( (Q Kᵀ) / √dₖ ) V',
    controls: [
      { key: 'head', label: 'Multi-Head Subspace', type: 'select', default: 'coref', options: [
        { value: 'coref', label: 'Head 1: Semantic Coreference ("it" → "animal")' },
        { value: 'syntax', label: 'Head 2: Grammatical Verb-Object Syntax' },
        { value: 'local', label: 'Head 3: Local Positional Context Window' },
      ]},
      { key: 'queryIdx', label: 'Active Query Token (0–9)', min: 0, max: 9, step: 1, default: 7, unit: '' },
      { key: 'scaleOn', label: '1/√dₖ Variance Scaling (dₖ=64)', type: 'select', default: 'scaled', options: [
        { value: 'scaled', label: 'Scaled by 1/√dₖ (Sharp, Healthy Gradients!)' },
        { value: 'unscaled', label: 'Unscaled Q·Kᵀ (Variance Explodes → 1-Hot Saturation!)' },
      ]},
    ],
    insight: {
      bottleneck: 'RNNs forced information from Token 1 to squeeze sequentially through T recurrent bottlenecks, blocking GPU parallelization and erasing long-range coreferences.',
      breakthrough: 'Vaswani et al. (2017) discarded recurrence completely! Every token projects into a Query (what I seek), Key (what I offer), and Value (my content). In ONE parallel matrix multiply QKᵀ, every token directly attends to every other token in O(1) path length—while dividing by √dₖ keeps dot-product variance at 1 so Softmax gradients never vanish!',
      formula: 'MultiHead(Q,K,V) = Concat(head₁, …, headₕ) Wᴼ,   Var(q·k) = dₖ ⇒ divide by √dₖ',
    },
    models: [
      { name: 'Original Transformer (Vaswani et al., Google)', year: '2017', impact: 'The paper that unified NLP, Vision, Audio, Biology & Robotics under one architecture.' },
      { name: 'BERT & GPT-1/2/3/4', year: '2018–2023', impact: 'Encoder-only bidirectional understanding (BERT) & decoder-only generative scaling (GPT).' },
      { name: 'ViT, AlphaFold 2, Gemini, Claude, LLaMA', year: '2020–2026', impact: 'Proved Attention generalizes effortlessly to image patches, protein folding, and multimodal tokens.' },
    ],
    init: () => ({ t: 0 }),
    step: (st, p, dt) => { st.t += dt; },
    render: (sim, gr, st, p) => {
      const { ctx, w, h } = sim;
      AILab.clearGrid(ctx, w, h, 36);
      const qIdx = Math.round(p.queryIdx);
      const prof = HEAD_PROFILES[p.head];
      const temp = p.scaleOn === 'scaled' ? 1.0 : 0.16; // unscaled explodes logits by sqrt(d_k)!
      const rawLogits = prof.logits(qIdx);
      const weights = AILab.softmax(rawLogits, temp);

      const n = SENTENCE.length;
      const yTok = h * 0.72;
      const yQ = h * 0.22;
      const xs = SENTENCE.map((_, i) => 34 + (i / (n - 1)) * (w - 68));

      // Header badge
      ctx.fillStyle = C.gold; ctx.font = '600 11.5px "JetBrains Mono", monospace';
      ctx.fillText(`Querying Token [${qIdx}]: "${SENTENCE[qIdx]}"   |   ${prof.name}`, 16, 22);

      // Draw glowing attention arcs from Query token to every Key/Value token
      weights.forEach((wt, k) => {
        if (wt < 0.012) return;
        const x1 = xs[qIdx], x2 = xs[k];
        const midX = (x1 + x2) / 2;
        const arcH = Math.min(h * 0.44, 52 + Math.abs(qIdx - k) * 28);
        ctx.save();
        ctx.strokeStyle = k === qIdx ? C.purple : (wt > 0.25 ? C.gold : C.cyan);
        ctx.globalAlpha = Math.min(1, 0.15 + wt * 1.45);
        ctx.lineWidth = 1.2 + wt * 7.5;
        ctx.shadowColor = ctx.strokeStyle; ctx.shadowBlur = wt > 0.2 ? 12 : 4;
        ctx.beginPath();
        ctx.moveTo(x1, yTok - 22);
        ctx.quadraticCurveTo(midX, yTok - 22 - arcH, x2, yTok - 22);
        ctx.stroke();

        // Traveling information packet along strong attention edges!
        if (wt > 0.08) {
          const u = (st.t * 0.85 + k * 0.17) % 1.0;
          const bx = (1 - u) * (1 - u) * x2 + 2 * (1 - u) * u * midX + u * u * x1;
          const by = (1 - u) * (1 - u) * (yTok - 22) + 2 * (1 - u) * u * (yTok - 22 - arcH) + u * u * (yTok - 22);
          AILab.drawGlowDot(ctx, bx, by, 3 + wt * 4, C.gold);
        }
        ctx.restore();
      });

      // Draw token pills + weight percentage bars underneath
      SENTENCE.forEach((tok, i) => {
        const cx = xs[i];
        const wt = weights[i];
        const isQ = i === qIdx;
        const bw = Math.max(44, (w - 50) / n - 4);
        AILab.drawRoundRect(ctx, cx - bw / 2, yTok - 18, bw, 32, 8,
          isQ ? 'rgba(240,196,25,0.22)' : `rgba(88,196,221,${0.06 + wt * 0.35})`,
          isQ ? C.gold : (wt > 0.2 ? C.cyan : 'rgba(148,163,184,0.28)'), isQ ? 2.2 : 1.3);
        ctx.fillStyle = isQ ? C.gold : C.white;
        ctx.font = '600 11px "Inter", sans-serif'; ctx.textAlign = 'center';
        ctx.fillText(tok, cx, yTok + 2);

        // Attention weight mini-bar below each token
        const barH = wt * 54;
        ctx.fillStyle = wt > 0.25 ? C.gold : C.cyan;
        ctx.fillRect(cx - 10, yTok + 22, 20, Math.max(2, barH));
        ctx.fillStyle = C.muted; ctx.font = '9.5px "JetBrains Mono", monospace';
        ctx.fillText(`${Math.round(wt * 100)}%`, cx, yTok + 36 + barH);
      });
      ctx.textAlign = 'left';

      // Right Canvas: Full 10×10 Self-Attention Matrix Heatmap!
      const gc = gr.ctx, gw = gr.w, gh = gr.h;
      AILab.clearGrid(gc, gw, gh, 36);
      const padL = 70, padT = 44;
      const cell = Math.min((gw - padL - 20) / n, (gh - padT - 34) / n);
      gc.fillStyle = C.muted; gc.font = '600 10.5px "JetBrains Mono", monospace';
      gc.fillText('Full Self-Attention Matrix softmax(QKᵀ/√dₖ)', padL, 18);
      gc.fillStyle = C.gold;
      gc.fillText(`Active Row: "${SENTENCE[qIdx]}" (${p.scaleOn === 'scaled' ? 'Scaled' : 'SATURATED!'})`, padL, 34);

      for (let r = 0; r < n; r++) {
        const rowW = AILab.softmax(prof.logits(r), temp);
        gc.fillStyle = r === qIdx ? C.gold : C.muted;
        gc.font = '10px "JetBrains Mono", monospace'; gc.textAlign = 'right';
        gc.fillText(SENTENCE[r], padL - 6, padT + (r + 0.68) * cell);
        for (let c = 0; c < n; c++) {
          const v = rowW[c];
          gc.fillStyle = r === qIdx
            ? `rgba(240, 196, 25, ${0.1 + 0.9 * v})`
            : `rgba(88, 196, 221, ${0.06 + 0.9 * v})`;
          gc.fillRect(padL + c * cell, padT + r * cell, cell - 2, cell - 2);
        }
      }
      // Highlight active query row
      gc.strokeStyle = C.gold; gc.lineWidth = 2;
      gc.strokeRect(padL - 1, padT + qIdx * cell - 1, n * cell, cell);
      gc.textAlign = 'left';

      // Entropy & Top Attended Token
      const entropy = -weights.reduce((s, x) => s + (x > 1e-6 ? x * Math.log2(x) : 0), 0);
      let topK = 0;
      weights.forEach((v, i) => { if (v > weights[topK]) topK = i; });
      return {
        readout: `"${SENTENCE[qIdx]}" → "${SENTENCE[topK]}" (${(weights[topK] * 100).toFixed(0)}%)`,
        metrics: [
          { k: 'Strongest Target', v: `"${SENTENCE[topK]}" (${(weights[topK] * 100).toFixed(0)}%)` },
          { k: 'Attention Entropy', v: `${entropy.toFixed(2)} bits` },
          { k: 'Path Length', v: 'O(1) Direct Hop' },
          { k: 'Softmax Health', v: p.scaleOn === 'scaled' ? 'SMOOTH GRADIENTS' : 'SATURATED!' },
        ],
      };
    },
  });

  /* ------------------------------------------------------------------------
     AI 06 — Positional Encoding & 3D RoPE (Rotary Position Embeddings)
     ------------------------------------------------------------------------ */
  AILab.register({
    id: 'ai-06', num: 6, gen: 2, era: '2021–2026',
    title: 'Positional Encoding & 3D RoPE (Rotary Embeddings)',
    keywords: 'rope rotary positional encoding llama long context relative attention complex',
    simTitle: '3D Complex-Plane RoPE Helix: Rotating Qₘ & Kₙ by Angle mθ',
    graphTitle: 'Relative Dot-Product Score ⟨Rₘq, Rₙk⟩ vs. Token Distance (m − n)',
    equation: '(Rₘ q)ᵀ (Rₙ k) = qᵀ R_{n−m} k   (Purely Relative Position!)',
    controls: [
      { key: 'posM', label: 'Query Position m', min: 0, max: 12, step: 1, default: 7, unit: '' },
      { key: 'posN', label: 'Key Position n', min: 0, max: 12, step: 1, default: 3, unit: '' },
      { key: 'base', label: 'RoPE Base Freq θ (Context Scale)', min: 0.25, max: 1.4, step: 0.05, default: 0.6, unit: 'rad' },
    ],
    insight: {
      bottleneck: 'Self-attention is completely permutation-invariant (a bag of words!). Adding fixed sinusoidal vectors to embeddings mixes position with semantics and breaks down when extrapolating beyond training context length.',
      breakthrough: 'RoPE (Su et al., 2021) encodes position m by ROTATING pairs of (Q, K) coordinates in 2D complex planes by angle mθᵢ! Because rotation matrices satisfy Rₘᵀ Rₙ = R_{n−m}, the attention score depends STRICTLY on relative distance (m − n)—unlocking 128K–2M token context windows via NTK/YaRN base-frequency scaling!',
      formula: 'R(mθ) = [[cos mθ, −sin mθ], [sin mθ, cos mθ]]  ⇒  ‖Rₘ q‖ = ‖q‖ (Norm Preserved!)',
    },
    models: [
      { name: 'RoFormer (Su et al.)', year: '2021', impact: 'Introduced Rotary Position Embedding—replacing additive sinusoidal PE everywhere.' },
      { name: 'LLaMA 1 / 2 / 3 & Mistral', year: '2023–24', impact: 'Scaled RoPE base from 10K → 500K for native 128K context windows.' },
      { name: 'Gemini, Qwen, DeepSeek, Gemma', year: '2024–26', impact: 'Universal positional standard across virtually every frontier open & closed LLM.' },
    ],
    init: () => ({ t: 0 }),
    step: (st, p, dt) => { st.t += dt; },
    render: (sim, gr, st, p) => {
      const { ctx, w, h } = sim;
      AILab.clearGrid(ctx, w, h, 36);
      const cam = { dist: 7.4, fov: 500 };

      // 3D Spine along X (token index 0..12) with rotated Q/K vectors in YZ complex plane!
      const spine = [];
      for (let i = 0; i <= 12; i++) {
        const x = -2.4 + (i / 12) * 4.8;
        const ang = i * p.base;
        const vy = 1.15 * Math.cos(ang), vz = 1.15 * Math.sin(ang);
        spine.push([x, vy, vz]);
        const isM = i === Math.round(p.posM), isN = i === Math.round(p.posN);
        const col = isM ? C.gold : isN ? C.cyan : 'rgba(148,163,184,0.35)';
        AILab.drawVector3D(ctx, w, h, [x, 0, 0], [x, vy, vz], col, isM ? `q_${i}` : isN ? `k_${i}` : '', isM || isN ? 2.8 : 1.4, cam);
        if (isM || isN) AILab.drawSphere3D(ctx, w, h, [x, vy, vz], 0.11, col, '', cam);
      }
      // Spine axis + smooth helix curve
      AILab.drawLine3D(ctx, w, h, [-2.6, 0, 0], [2.6, 0, 0], 'rgba(203,213,225,0.45)', 1.5, false, cam);
      for (let i = 0; i < spine.length - 1; i++) {
        AILab.drawLine3D(ctx, w, h, spine[i], spine[i + 1], 'rgba(88,196,221,0.48)', 1.8, false, cam);
      }
      AILab.draw3DHint(ctx, w, h);

      // Graph: Multi-frequency RoPE relative similarity kernel vs relative offset (m - n)
      const pts = [];
      const freqs = [p.base, p.base * 0.45, p.base * 0.2, p.base * 0.08];
      const evalSim = (d) => freqs.reduce((s, f) => s + Math.cos(d * f), 0) / freqs.length;
      for (let d = -12; d <= 12; d += 0.25) pts.push([d, evalSim(d)]);
      const relD = p.posM - p.posN;
      const curSim = evalSim(relD);

      AILab.drawPlot(gr.ctx, gr.w, gr.h, {
        xMin: -12, xMax: 12, yMin: -0.6, yMax: 1.15,
        xLabel: 'Relative Token Distance (m − n)', yLabel: 'Multi-Freq RoPE Dot Product',
        series: [{ pts, color: C.cyan, width: 2.5, label: 'RoPE Kernel Σ cos((m−n)θᵢ)' }],
        markers: [{ x: relD, y: curSim, color: C.gold, r: 6, label: `Δ=${relD}` }],
      });

      return {
        readout: `Relative Δ = m − n = ${relD} · Angle Δθ = ${(relD * p.base).toFixed(2)} rad`,
        metrics: [
          { k: 'Relative Offset', v: `${relD} tokens` },
          { k: 'Relative Angle', v: `${((relD * p.base * 180) / Math.PI).toFixed(0)}°` },
          { k: 'RoPE Similarity', v: curSim.toFixed(3) },
          { k: 'Vector Norm', v: '1.000 (Preserved!)' },
        ],
      };
    },
  });

  /* ------------------------------------------------------------------------
     AI 07 — Autoregressive Decoding, Temperature, Top-p & KV-Cache
     ------------------------------------------------------------------------ */
  const NEXT_TOKENS = [
    { tok: 'tired', logit: 5.2 },
    { tok: 'exhausted', logit: 4.4 },
    { tok: 'wide', logit: 3.6 },
    { tok: 'afraid', logit: 3.1 },
    { tok: 'sleepy', logit: 2.7 },
    { tok: 'busy', logit: 2.0 },
    { tok: 'quantum', logit: 0.7 },
    { tok: 'banana', logit: -0.6 },
  ];

  AILab.register({
    id: 'ai-07', num: 7, gen: 2, era: '2020–2026',
    title: 'Decoding (Temp / Top-p) & KV-Cache (MHA → GQA → MLA)',
    keywords: 'temperature top-p nucleus sampling kv cache gqa mla deepseek inference memory',
    simTitle: 'Live Next-Token Probability Sculpting (Temperature T & Nucleus Top-p)',
    graphTitle: 'KV-Cache VRAM Footprint at Long Context: MHA vs. GQA vs. DeepSeek MLA',
    equation: 'P(wᵢ) = exp(zᵢ / T) / Σ exp(zⱼ / T),   KV_bytes = 2 · L · n_kv · d_h · N · b',
    controls: [
      { key: 'temp', label: 'Sampling Temperature T', min: 0.15, max: 2.2, step: 0.05, default: 0.85, unit: '' },
      { key: 'topP', label: 'Nucleus Top-p Cutoff', min: 0.35, max: 1.0, step: 0.05, default: 0.85, unit: '' },
      { key: 'ctxK', label: 'Context Length N (×1K)', min: 4, max: 128, step: 4, default: 64, unit: 'K' },
    ],
    insight: {
      bottleneck: 'Naively recomputing Attention for every generated token costs O(T³) FLOPs; caching past Keys & Values drops compute to O(T²) — but for a 70B model at 128K context, the raw MHA KV-Cache balloons past 160 GB, hitting the GPU memory-bandwidth wall!',
      breakthrough: 'Grouped-Query Attention (GQA, LLaMA-3) shares K/V heads across 8 Query heads (8× smaller cache), and Multi-Head Latent Attention (MLA, DeepSeek-V2/V3) compresses K & V into a low-rank latent vector—slashing KV-Cache memory by >93% without losing accuracy!',
      formula: 'GQA: 8× KV Compression   |   DeepSeek MLA: ~15–20× KV Latent Compression',
    },
    models: [
      { name: 'GPT-3 / GPT-4 / Claude', year: '2020–26', impact: 'Popularized Temperature & Nucleus Top-p sampling + KV-Cache serving engines (vLLM).' },
      { name: 'LLaMA-2/3 & Gemma 2 (GQA)', year: '2023–24', impact: 'Standardized Grouped-Query Attention to slash decode memory bandwidth by 8×.' },
      { name: 'DeepSeek-V2 / V3 (MLA)', year: '2024–25', impact: 'Compressed KV-Cache into a joint low-rank latent vector for ultra-cheap 128K inference.' },
    ],
    init: () => ({ t: 0 }),
    step: (st, p, dt) => { st.t += dt; },
    render: (sim, gr, st, p) => {
      const { ctx, w, h } = sim;
      const probs = AILab.softmax(NEXT_TOKENS.map((x) => x.logit), p.temp);
      // Determine Nucleus Top-p kept tokens
      let cum = 0;
      const kept = probs.map((pr, idx) => {
        const keep = idx === 0 || cum < p.topP;
        cum += pr;
        return keep;
      });
      const bars = NEXT_TOKENS.map((x, i) => ({
        label: x.tok,
        v: probs[i],
        color: kept[i] ? (i === 0 ? C.gold : C.cyan) : 'rgba(148,163,184,0.28)',
        valText: `${(probs[i] * 100).toFixed(0)}%`,
      }));
      AILab.drawPlot(ctx, w, h, {
        xMin: 0, xMax: NEXT_TOKENS.length, yMin: 0, yMax: 1.05,
        xLabel: 'Candidate Next Tokens ("...because it was too ___")',
        yLabel: `Token Probabilities (Gold/Cyan = Kept by Top-p ≤ ${p.topP.toFixed(2)})`,
        bars,
      });

      // Right Graph: KV-Cache GB vs Context Length (K tokens) for 70B-class model
      const ptsMha = [], ptsGqa = [], ptsMla = [];
      for (let k = 4; k <= 128; k += 4) {
        // 80 layers, d=8192 FP16: MHA ~2.5 GB/K, GQA(8x) ~0.31 GB/K, MLA ~0.14 GB/K
        ptsMha.push([k, k * 1.25]);
        ptsGqa.push([k, k * 0.156]);
        ptsMla.push([k, k * 0.072]);
      }
      const curMha = p.ctxK * 1.25, curGqa = p.ctxK * 0.156, curMla = p.ctxK * 0.072;
      AILab.drawPlot(gr.ctx, gr.w, gr.h, {
        xMin: 4, xMax: 128, yMin: 0, yMax: 170,
        xLabel: 'Context Length (K Tokens)', yLabel: '70B Model KV-Cache VRAM (GB)',
        hLines: [{ y: 80, color: C.coral, label: 'Single H100 80GB VRAM Limit!' }],
        series: [
          { pts: ptsMha, color: C.coral, width: 2.4, label: 'MHA (1×)' },
          { pts: ptsGqa, color: C.gold, width: 2.4, label: 'GQA (8×)' },
          { pts: ptsMla, color: C.cyan, width: 2.6, label: 'MLA (17×)' },
        ],
        markers: [
          { x: p.ctxK, y: curMha, color: C.coral, r: 5 },
          { x: p.ctxK, y: curGqa, color: C.gold, r: 5 },
          { x: p.ctxK, y: curMla, color: C.cyan, r: 5 },
        ],
      });

      const keptCnt = kept.filter(Boolean).length;
      return {
        readout: `T = ${p.temp.toFixed(2)} · Top-p keeps ${keptCnt}/8 tokens`,
        metrics: [
          { k: 'Top-1 Prob', v: `${(probs[0] * 100).toFixed(1)}% ("tired")` },
          { k: 'MHA KV @ N', v: `${curMha.toFixed(1)} GB` },
          { k: 'GQA KV @ N', v: `${curGqa.toFixed(1)} GB` },
          { k: 'DeepSeek MLA', v: `${curMla.toFixed(1)} GB` },
        ],
      };
    },
  });
})();
