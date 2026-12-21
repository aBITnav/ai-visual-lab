/*
 * Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
 * Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
 * SPDX-License-Identifier: LicenseRef-EASL-1.0
 * https://eabhisoft.github.io/eAbhiSoft/license.html
 */

/* ==========================================================================
   Generation III — Modern Efficiency & Architectural Frontiers (Modules 08–11)
     ai-08: FlashAttention & IO-Aware GPU Tiling (HBM vs. On-Chip SRAM)
     ai-09: Sparse Mixture of Experts (MoE) & Conditional Token Routing
     ai-10: State Space Models (Mamba / Selective SSM) vs. Attention
     ai-11: LoRA & QLoRA (3D Low-Rank Matrix Adaptation)
   ========================================================================== */
(() => {
  const C = AILab.COLORS;

  /* ------------------------------------------------------------------------
     AI 08 — FlashAttention & IO-Aware GPU Tiling
     ------------------------------------------------------------------------ */
  AILab.register({
    id: 'ai-08', num: 8, gen: 3, era: '2022–2025',
    title: 'FlashAttention & IO-Aware GPU Tiling (HBM vs. SRAM)',
    keywords: 'flashattention hbm sram tiling online softmax memory wall dao io aware',
    simTitle: 'GPU Memory Hierarchy: Standard O(N²) HBM Thrashing vs. Flash SRAM Tiling',
    graphTitle: 'Attention Activation Memory O(N²) vs. O(N) & Wall-Clock Speedup',
    equation: 'm_new = max(m, m̃),   l_new = e^{m−m_new} l + e^{m̃−m_new} l̃   (Online Softmax!)',
    controls: [
      { key: 'mode', label: 'Attention Kernel', type: 'select', default: 'flash', options: [
        { value: 'flash', label: 'FlashAttention (Fused SRAM Tiles — Exact Math, O(N) Mem!)' },
        { value: 'std', label: 'Standard Attention (Materializes Full N×N Matrix in Slow HBM!)' },
      ]},
      { key: 'seqK', label: 'Sequence Length N (×1K)', min: 2, max: 64, step: 2, default: 16, unit: 'K' },
      { key: 'tile', label: 'SRAM Tile Blocks (B)', min: 4, max: 8, step: 1, default: 4, unit: '×' },
    ],
    insight: {
      bottleneck: 'Modern GPUs (H100/B200) compute matrix multiplies at 1,000+ TFLOPS, yet HBM memory bandwidth is only ~3.3 TB/s! Standard attention writes the gigantic N×N score matrix S and probability matrix P out to slow HBM and reads them back—leaving Tensor Cores idle 80% of the time!',
      breakthrough: 'Tri Dao et al. (2022) realized you can compute EXACT attention without EVER materializing the N×N matrix in HBM! By loading tiny Q, K, V tiles into blazing-fast 19 TB/s on-chip SRAM and maintaining running Online Softmax statistics (m, l), FlashAttention cuts HBM traffic by 5–20× and drops memory from O(N²) to O(N)!',
      formula: 'HBM Accesses: Standard Θ(N² + Nd)   vs.   FlashAttention Θ(N² d² / M_SRAM)',
    },
    models: [
      { name: 'FlashAttention-1 / 2 / 3 (Tri Dao)', year: '2022–24', impact: '2–4× faster exact training & 10–20× memory reduction—now PyTorch/JAX default.' },
      { name: 'Ring Attention & Context Parallelism', year: '2023–25', impact: 'Extended tiled online softmax across multi-GPU rings to train 1M–10M contexts!' },
      { name: 'LLaMA-3, Gemini 1.5/2.5, Claude, DeepSeek', year: '2024–26', impact: 'Every long-context frontier model relies directly on IO-aware fused attention kernels.' },
    ],
    init: () => ({ t: 0 }),
    step: (st, p, dt) => { st.t += dt; },
    render: (sim, gr, st, p) => {
      const { ctx, w, h } = sim;
      AILab.clearGrid(ctx, w, h, 36);
      const isFlash = p.mode === 'flash';
      const B = Math.round(p.tile);
      const step = Math.floor(st.t * 3.2) % (B * B);
      const ti = Math.floor(step / B), tj = step % B;

      // Left box: Slow Giant HBM (80 GB, 3.3 TB/s)
      const hbmX = 24, hbmY = 48, hbmW = w * 0.44, hbmH = h - 92;
      AILab.drawRoundRect(ctx, hbmX, hbmY, hbmW, hbmH, 12, 'rgba(252,98,85,0.08)', C.coral, 1.8);
      ctx.fillStyle = C.coral; ctx.font = '600 11px "JetBrains Mono", monospace';
      ctx.fillText('GPU HBM (80 GB · Slow 3.3 TB/s)', hbmX + 10, hbmY + 18);

      // Right box: Fast Tiny On-Chip SRAM (20 MB, 19 TB/s)
      const sramX = w * 0.56, sramY = 64, sramW = w * 0.39, sramH = h - 124;
      AILab.drawRoundRect(ctx, sramX, sramY, sramW, sramH, 12, 'rgba(88,196,221,0.10)', C.cyan, 2.0);
      ctx.fillStyle = C.cyan;
      ctx.fillText('On-Chip SRAM (20 MB · 19 TB/s!)', sramX + 10, sramY + 18);

      // Draw Q, K, V strips inside HBM
      const cell = Math.min(26, (hbmW - 44) / B);
      const gx = hbmX + 18, gy = hbmY + 46;
      ctx.fillStyle = C.muted; ctx.font = '10px "JetBrains Mono", monospace';
      ctx.fillText(isFlash ? 'Q, K, V Tiles (No N×N Matrix!)' : 'Materialized N×N Matrix S & P!', gx, gy - 8);
      for (let r = 0; r < B; r++) {
        for (let c = 0; c < B; c++) {
          const active = r === ti && c === tj;
          if (isFlash) {
            // Only show Q strip (col 0) & K,V strip (row 0) in HBM, no N×N grid!
            if (c === 0 || r === 0) {
              ctx.fillStyle = active || r === ti || c === tj ? 'rgba(88,196,221,0.55)' : 'rgba(148,163,184,0.18)';
              ctx.fillRect(gx + c * (cell + 3), gy + r * (cell + 3), cell, cell);
            }
          } else {
            ctx.fillStyle = active ? C.coral : 'rgba(252,98,85,0.28)';
            ctx.fillRect(gx + c * (cell + 3), gy + r * (cell + 3), cell, cell);
          }
        }
      }

      // Inside SRAM: Fused Tile Compute Box
      const tx = sramX + sramW * 0.5, ty = sramY + sramH * 0.52;
      AILab.drawRoundRect(ctx, sramX + 18, ty - 42, sramW - 36, 84, 10,
        isFlash ? 'rgba(240,196,25,0.14)' : 'rgba(252,98,85,0.12)', isFlash ? C.gold : C.coral, 1.8);
      ctx.fillStyle = C.white; ctx.font = '600 11px "JetBrains Mono", monospace'; ctx.textAlign = 'center';
      ctx.fillText(isFlash ? `Fused Tile (Q_${ti} × K_${tj}ᵀ)` : `Unfused Pass ${step % 3 === 0 ? 'S=QKᵀ' : step % 3 === 1 ? 'P=softmax(S)' : 'O=PV'}`, tx, ty - 14);
      ctx.fillStyle = isFlash ? C.gold : C.coral;
      ctx.fillText(isFlash ? 'Online Softmax (m, l) → Acc O' : 'Write N×N Back to HBM!', tx, ty + 10);
      ctx.fillStyle = C.green; ctx.font = '10px "JetBrains Mono", monospace';
      ctx.fillText(isFlash ? '0 Intermediate HBM Writes!' : '3× Heavy HBM Round-Trips!', tx, ty + 30);
      ctx.textAlign = 'left';

      // Animated data bus arrows between HBM and SRAM
      const pulse = 0.5 + 0.5 * Math.sin(st.t * 8);
      AILab.drawVector(ctx, hbmX + hbmW + 4, h * 0.44, sramX - 4, h * 0.44, C.cyan, 'Load Tile', 2.0);
      if (!isFlash) {
        AILab.drawVector(ctx, sramX - 4, h * 0.58, hbmX + hbmW + 4, h * 0.58, C.coral, 'N² Write!', 2.4 + pulse);
      } else {
        AILab.drawVector(ctx, sramX - 4, h * 0.58, hbmX + hbmW + 4, h * 0.58, C.green, 'Final O only', 1.7);
      }

      // Right Graph: Attention Activation Memory (GB) vs Sequence Length N (K tokens)
      const ptsStd = [], ptsFlash = [];
      for (let k = 2; k <= 64; k += 2) {
        // 32 heads, fp16: Standard = 2 * 32 * (k*1024)^2 bytes / 1e9 ≈ 0.067 * k^2 GB
        ptsStd.push([k, Math.min(120, 0.067 * k * k)]);
        ptsFlash.push([k, 0.035 * k]);
      }
      const memStd = 0.067 * p.seqK * p.seqK;
      const memFlash = 0.035 * p.seqK;
      AILab.drawPlot(gr.ctx, gr.w, gr.h, {
        xMin: 2, xMax: 64, yMin: 0, yMax: 120,
        xLabel: 'Sequence Length N (K Tokens)', yLabel: 'Attention Memory Footprint (GB)',
        hLines: [{ y: 80, color: C.coral, label: 'H100 80GB OOM Wall' }],
        series: [
          { pts: ptsStd, color: C.coral, width: 2.5, label: 'Standard O(N²)' },
          { pts: ptsFlash, color: C.cyan, width: 2.8, label: 'FlashAttention O(N)' },
        ],
        markers: [
          { x: p.seqK, y: Math.min(118, memStd), color: C.coral, r: 5 },
          { x: p.seqK, y: memFlash, color: C.cyan, r: 5 },
        ],
      });

      return {
        readout: `N = ${p.seqK}K · Flash saves ${(memStd / memFlash).toFixed(0)}× VRAM!`,
        metrics: [
          { k: 'Standard O(N²)', v: `${memStd.toFixed(1)} GB` },
          { k: 'FlashAttention O(N)', v: `${memFlash.toFixed(2)} GB` },
          { k: 'Memory Reduction', v: `${(memStd / memFlash).toFixed(0)}× smaller` },
          { k: 'Numerical Accuracy', v: '100% EXACT!' },
        ],
      };
    },
  });

  /* ------------------------------------------------------------------------
     AI 09 — Sparse Mixture of Experts (MoE) & Conditional Routing
     ------------------------------------------------------------------------ */
  const EXPERTS = ['Math', 'Code', 'Syntax', 'Logic', 'World', 'Style', 'Multiling', 'Tool'];
  const MOE_TOKENS = [
    { tok: 'def', top: [1, 2] },
    { tok: '∫x²dx', top: [0, 3] },
    { tok: 'Tokyo', top: [4, 6] },
    { tok: 'therefore', top: [3, 2] },
    { tok: 'SELECT', top: [1, 7] },
    { tok: 'poem', top: [5, 2] },
  ];

  AILab.register({
    id: 'ai-09', num: 9, gen: 3, era: '2021–2026',
    title: 'Sparse Mixture of Experts (MoE) & Token Routing',
    keywords: 'moe mixture of experts router sparse top-k deepseek mixtral gemini active parameters',
    simTitle: 'Conditional Top-K Token Router: Huge Capacity at Constant Per-Token FLOPs',
    graphTitle: 'Expert Load Distribution & Auxiliary Load-Balancing Loss',
    equation: 'y = Σ_{i ∈ TopK(G(x))} Gᵢ(x) · Eᵢ(x),   Active FLOPs = (K / E) × Dense',
    controls: [
      { key: 'topK', label: 'Active Experts per Token (Top-K)', min: 1, max: 4, step: 1, default: 2, unit: 'of 8' },
      { key: 'balance', label: 'Load-Balancing Strength α', min: 0.0, max: 1.0, step: 0.05, default: 0.85, unit: '' },
      { key: 'totalB', label: 'Total Model Capacity', min: 56, max: 671, step: 15, default: 671, unit: 'B' },
    ],
    insight: {
      bottleneck: 'In dense Transformers, EVERY single token must multiply against ALL 100% of FFN weights—so scaling a dense model to 600B+ parameters makes both training and inference prohibitively expensive!',
      breakthrough: 'Replace the single dense FFN with E specialized Expert FFNs + a tiny linear Router G(x) = softmax(W_g x) that activates only Top-K experts (e.g. 2 of 8, or 8 of 256 in DeepSeek-V3) per token! Decoupling total knowledge capacity from per-token FLOPs unlocks 5–15× cheaper frontier intelligence—provided an auxiliary load-balancing loss (or bias term) prevents "Router Collapse" onto 1 overused expert!',
      formula: 'DeepSeek-V3: 671B Total Params  |  Only 37B Active per Token (5.5% FLOPs!)',
    },
    models: [
      { name: 'Switch Transformer & GShard (Google)', year: '2021', impact: 'Proved trillion-parameter sparse routing scales smoothly across TPU pods.' },
      { name: 'Mixtral 8×7B (Mistral AI)', year: '2023', impact: '46.7B total / 12.9B active—beat LLaMA-2 70B at 5× lower inference cost!' },
      { name: 'Gemini 1.5/2.5, DeepSeek-V3 (671B/37B), Qwen-MoE', year: '2024–26', impact: 'Dominant frontier architecture—combining shared experts + fine-grained sparse experts.' },
    ],
    init: () => ({ t: 0 }),
    step: (st, p, dt) => { st.t += dt; },
    render: (sim, gr, st, p) => {
      const { ctx, w, h } = sim;
      AILab.clearGrid(ctx, w, h, 36);
      const K = Math.round(p.topK);
      const tokIdx = Math.floor(st.t * 1.1) % MOE_TOKENS.length;
      const curTok = MOE_TOKENS[tokIdx];

      // Determine active expert indices for current token
      const activeSet = new Set();
      if (p.balance < 0.2) {
        // Router collapse! Every token piles into Expert 0 & 1!
        for (let k = 0; k < K; k++) activeSet.add(k);
      } else {
        curTok.top.slice(0, K).forEach((e) => activeSet.add(e));
        for (let e = 0; activeSet.size < K; e++) activeSet.add((curTok.top[0] + e * 3) % 8);
      }

      // Left: Token Node -> Center: Router Gate -> Right: 8 Expert FFNs
      const xTok = w * 0.14, xRtr = w * 0.42, xExp = w * 0.78;
      const yMid = h * 0.52;

      AILab.drawRoundRect(ctx, xTok - 44, yMid - 24, 88, 48, 10, 'rgba(240,196,25,0.16)', C.gold, 2.2);
      ctx.fillStyle = C.gold; ctx.font = '600 13px "JetBrains Mono", monospace'; ctx.textAlign = 'center';
      ctx.fillText(`"${curTok.tok}"`, xTok, yMid + 5);

      AILab.drawVector(ctx, xTok + 46, yMid, xRtr - 48, yMid, C.cyan, 'x', 2.2);

      AILab.drawRoundRect(ctx, xRtr - 46, yMid - 34, 92, 68, 12, 'rgba(88,196,221,0.14)', C.cyan, 2.0);
      ctx.fillStyle = C.white; ctx.font = '600 11.5px "JetBrains Mono", monospace';
      ctx.fillText('Router', xRtr, yMid - 6);
      ctx.fillStyle = C.cyan; ctx.font = '10.5px "JetBrains Mono", monospace';
      ctx.fillText(`Top-${K} / 8`, xRtr, yMid + 14);

      EXPERTS.forEach((name, i) => {
        const ey = 36 + (i / 7) * (h - 72);
        const on = activeSet.has(i);
        ctx.save();
        ctx.strokeStyle = on ? C.gold : 'rgba(148,163,184,0.18)';
        ctx.lineWidth = on ? 2.6 : 1.0;
        if (on) { ctx.shadowColor = C.gold; ctx.shadowBlur = 10; }
        ctx.beginPath(); ctx.moveTo(xRtr + 46, yMid); ctx.lineTo(xExp - 52, ey); ctx.stroke();
        if (on) {
          const u = (st.t * 1.4 + i * 0.13) % 1.0;
          AILab.drawGlowDot(ctx, xRtr + 46 + (xExp - 98) * u, yMid + (ey - yMid) * u, 4.5, C.gold);
        }
        ctx.restore();

        AILab.drawRoundRect(ctx, xExp - 50, ey - 14, 100, 28, 7,
          on ? 'rgba(240,196,25,0.22)' : 'rgba(15,23,42,0.8)',
          on ? C.gold : 'rgba(148,163,184,0.25)', on ? 2.0 : 1.1);
        ctx.fillStyle = on ? C.gold : C.muted;
        ctx.font = '600 10.5px "JetBrains Mono", monospace'; ctx.textAlign = 'center';
        ctx.fillText(`E${i + 1}: ${name}`, xExp, ey + 4);
      });
      ctx.textAlign = 'left';

      // Graph: Expert Utilization Bar Chart (shows Router Collapse when α → 0!)
      const bars = EXPERTS.map((name, i) => {
        const balanced = 1 / 8 + 0.025 * Math.sin(i * 1.9 + 1);
        const collapsed = i === 0 ? 0.62 : i === 1 ? 0.24 : 0.023;
        const load = collapsed * (1 - p.balance) + balanced * p.balance;
        return {
          label: `E${i + 1}`,
          v: load,
          color: load > 0.28 ? C.coral : activeSet.has(i) ? C.gold : C.cyan,
          valText: `${(load * 100).toFixed(0)}%`,
        };
      });
      AILab.drawPlot(gr.ctx, gr.w, gr.h, {
        xMin: 0, xMax: 8, yMin: 0, yMax: 0.72,
        xLabel: 'Expert Sub-Networks (E1–E8)', yLabel: 'Token Routing Fraction (Ideal = 12.5%)',
        hLines: [{ y: 0.125, color: C.green, label: 'Ideal Balanced Load (12.5%)' }],
        bars,
      });

      const activeB = p.totalB * (K / 8);
      return {
        readout: `Token "${curTok.tok}" → Active ${activeB.toFixed(0)}B / ${p.totalB}B`,
        metrics: [
          { k: 'Total Capacity', v: `${p.totalB}B params` },
          { k: 'Active / Token', v: `${activeB.toFixed(0)}B (${((K / 8) * 100).toFixed(0)}%)` },
          { k: 'FLOP Speedup', v: `${(8 / K).toFixed(1)}× cheaper` },
          { k: 'Router Health', v: p.balance < 0.25 ? 'ROUTER COLLAPSE!' : 'BALANCED' },
        ],
      };
    },
  });

  /* ------------------------------------------------------------------------
     AI 10 — State Space Models (Mamba / Selective SSM) vs. Attention
     ------------------------------------------------------------------------ */
  AILab.register({
    id: 'ai-10', num: 10, gen: 3, era: '2023–2026',
    title: 'State Space Models (Mamba / Selective SSM)',
    keywords: 'mamba ssm state space model linear time selective scan o(n) jamba',
    simTitle: 'Input-Selective State Compression: hₜ = Ā(xₜ)hₜ₋₁ + B̄(xₜ)xₜ (O(1) Memory!)',
    graphTitle: 'Inference Throughput & Cost: Transformer O(N²) vs. Mamba SSM O(N)',
    equation: 'hₜ = Ā(Δ(xₜ)) hₜ₋₁ + B̄(xₜ) xₜ,   yₜ = C(xₜ) hₜ   (O(1) State Size!)',
    controls: [
      { key: 'selectivity', label: 'Input Selectivity Δ(xₜ)', min: 0.1, max: 1.0, step: 0.05, default: 0.85, unit: '' },
      { key: 'ctxK', label: 'Sequence Length (×1K)', min: 4, max: 256, step: 4, default: 64, unit: 'K' },
    ],
    insight: {
      bottleneck: 'Transformers grow a KV-Cache linearly with sequence length and pay quadratic O(N²) attention cost—making million-token continuous streams (genomics, audio, telemetry, video) brutally expensive.',
      breakthrough: 'Albert Gu & Tri Dao’s Mamba (2023) made classic linear State Space Models INPUT-SELECTIVE: parameters (Δ, B, C) are dynamic functions of the current token xₜ! Important tokens open Δ to write into the fixed-size latent state hₜ, while filler tokens shrink Δ to skip past—giving O(N) parallel hardware-aware scan during training and O(1) constant-memory inference!',
      formula: 'KV-Cache: Transformer O(N) growing   vs.   Mamba SSM O(1) Fixed State!',
    },
    models: [
      { name: 'S4 & Mamba / Mamba-2 (Gu & Dao)', year: '2022–24', impact: 'Matched Transformer perplexity with 5× higher throughput on long sequences.' },
      { name: 'Jamba (AI21) & Zamba / Nemotron-H', year: '2024–25', impact: 'Hybrid Mamba + Attention blocks combining O(1) long memory with exact needle-in-haystack recall!' },
    ],
    init: () => ({ t: 0 }),
    step: (st, p, dt) => { st.t += dt; },
    render: (sim, gr, st, p) => {
      const { ctx, w, h } = sim;
      AILab.clearGrid(ctx, w, h, 36);
      const stream = [
        { tok: 'KEY=42', imp: 1.0 },
        { tok: 'um', imp: 0.12 },
        { tok: 'noise', imp: 0.08 },
        { tok: 'ignore', imp: 0.1 },
        { tok: 'RULE:×2', imp: 0.95 },
        { tok: 'filler', imp: 0.1 },
        { tok: 'QUERY?', imp: 0.9 },
      ];
      const idx = Math.floor(st.t * 1.2) % stream.length;
      const cur = stream[idx];
      const gate = cur.imp * p.selectivity + (1 - p.selectivity) * 0.5;

      // Draw token stream belt on left feeding into Fixed-Size Latent State Box h_t
      const bx = w * 0.56, by = h * 0.48;
      stream.forEach((s, i) => {
        const y = 44 + (i / (stream.length - 1)) * (h - 88);
        const isCur = i === idx;
        const col = s.imp > 0.5 ? C.gold : C.muted;
        AILab.drawRoundRect(ctx, 22, y - 14, 96, 28, 7,
          isCur ? 'rgba(240,196,25,0.22)' : 'rgba(15,23,42,0.8)', isCur ? C.gold : 'rgba(148,163,184,0.25)', isCur ? 2 : 1);
        ctx.fillStyle = isCur ? C.gold : col; ctx.font = '600 11px "JetBrains Mono", monospace'; ctx.textAlign = 'center';
        ctx.fillText(s.tok, 70, y + 4);
        if (isCur) {
          AILab.drawVector(ctx, 122, y, bx - 88, by, gate > 0.5 ? C.gold : C.coral, `Δ(x)=${gate.toFixed(2)}`, 2.4);
        }
      });

      // Fixed-size Recurrent State h_t (with pulsing memory rings)
      AILab.drawRoundRect(ctx, bx - 84, by - 58, 168, 116, 14, 'rgba(88,196,221,0.12)', C.cyan, 2.2);
      ctx.fillStyle = C.cyan; ctx.font = '600 12px "JetBrains Mono", monospace'; ctx.textAlign = 'center';
      ctx.fillText('Fixed State hₜ', bx, by - 26);
      ctx.fillStyle = C.white; ctx.font = '11px "JetBrains Mono", monospace';
      ctx.fillText('O(1) Memory Size', bx, by - 6);
      ctx.fillStyle = gate > 0.5 ? C.green : C.coral;
      ctx.fillText(gate > 0.5 ? 'WRITE: Store Signal!' : 'SKIP: Preserve State!', bx, by + 18);
      ctx.fillStyle = C.gold; ctx.font = '10px "JetBrains Mono", monospace';
      ctx.fillText(`Keep Ā = ${(1 - gate * 0.6).toFixed(2)}`, bx, by + 40);
      ctx.textAlign = 'left';

      // Graph: Relative Inference Cost / Token vs Sequence Length (Transformer O(N) vs Mamba O(1))
      const ptsTr = [], ptsMamba = [];
      for (let k = 4; k <= 256; k += 8) {
        ptsTr.push([k, 1 + k * 0.18]);
        ptsMamba.push([k, 1.4]); // O(1) constant per generated token!
      }
      const trCost = 1 + p.ctxK * 0.18;
      AILab.drawPlot(gr.ctx, gr.w, gr.h, {
        xMin: 4, xMax: 256, yMin: 0, yMax: 50,
        xLabel: 'Context Length N (K Tokens)', yLabel: 'Relative Decode Latency / Token',
        series: [
          { pts: ptsTr, color: C.coral, width: 2.5, label: 'Transformer KV-Scan O(N)' },
          { pts: ptsMamba, color: C.cyan, width: 2.8, label: 'Mamba SSM O(1)' },
        ],
        markers: [
          { x: p.ctxK, y: trCost, color: C.coral, r: 5 },
          { x: p.ctxK, y: 1.4, color: C.cyan, r: 5 },
        ],
      });

      return {
        readout: `Token "${cur.tok}" · Gate Δ = ${gate.toFixed(2)} · ${(trCost / 1.4).toFixed(1)}× faster @ ${p.ctxK}K`,
        metrics: [
          { k: 'Current Gate Δ(x)', v: gate.toFixed(2) },
          { k: 'Memory @ 256K', v: 'O(1) Constant!' },
          { k: `Speedup @ ${p.ctxK}K`, v: `${(trCost / 1.4).toFixed(1)}×` },
          { k: 'Tradeoff', v: 'Hybrid + Attn best recall' },
        ],
      };
    },
  });

  /* ------------------------------------------------------------------------
     AI 11 — LoRA & QLoRA (3D Low-Rank Matrix Adaptation)
     ------------------------------------------------------------------------ */
  AILab.register({
    id: 'ai-11', num: 11, gen: 3, era: '2021–2026',
    title: 'LoRA & QLoRA — Low-Rank Adaptation (3D)',
    keywords: 'lora qlora peft fine tuning low rank matrix adaptation frozen weights',
    simTitle: '3D Matrix Decomposition: Frozen W₀ (d×d) + Tiny Trainable B·A (rank r)',
    graphTitle: 'Trainable Parameters (%) vs. Adapter Rank r (d = 4096)',
    equation: 'h = W₀ x + (α / r) · B A x,   B ∈ ℝ^{d×r},  A ∈ ℝ^{r×d}   (r ≪ d)',
    controls: [
      { key: 'rank', label: 'LoRA Rank r', min: 4, max: 128, step: 4, default: 16, unit: '' },
      { key: 'dim', label: 'Model Hidden Dim d', min: 2048, max: 8192, step: 1024, default: 4096, unit: '' },
    ],
    insight: {
      bottleneck: 'Full fine-tuning of a 70B LLM requires storing weights + gradients + AdamW fp32 states (>800 GB VRAM!) and creates a separate 140 GB checkpoint for every single downstream task.',
      breakthrough: 'Hu et al. (2021) discovered that task-specific weight updates ΔW live inside an astonishingly low intrinsic rank (r = 8 to 32)! Freeze the giant d×d matrix W₀ (quantized to 4-bit in QLoRA) and train only two razor-thin matrices B (d×r) and A (r×d). At deployment, merge W = W₀ + BA for ZERO extra inference latency!',
      formula: 'Trainable Ratio = 2 r / d   (For r=16, d=4096 → Only 0.78% of weights!)',
    },
    models: [
      { name: 'LoRA (Microsoft, Hu et al.)', year: '2021', impact: 'Democratized LLM & Diffusion fine-tuning down to a single consumer GPU.' },
      { name: 'QLoRA (Dettmers et al.)', year: '2023', impact: '4-bit NormalFloat + LoRA enabled fine-tuning 65B models on one 48GB GPU!' },
      { name: 'Multi-LoRA Serving (S-LoRA / vLLM)', year: '2024–26', impact: 'Serves 1,000+ custom customer adapters concurrently atop ONE frozen base LLM.' },
    ],
    init: () => ({ t: 0 }),
    step: (st, p, dt) => { st.t += dt; },
    render: (sim, gr, st, p) => {
      const { ctx, w, h } = sim;
      AILab.clearGrid(ctx, w, h, 36);
      const cam = { dist: 7.4, fov: 490 };

      // 3D giant frozen cube W0 on left, thin trainable A & B slabs on right!
      AILab.drawBox3D(ctx, w, h, -1.4, 0, 0, 1.9, 1.9, 0.35, 'rgba(148,163,184,0.65)', 'rgba(59,130,246,0.16)', cam);
      const rVis = 0.14 + (p.rank / 128) * 0.55;
      AILab.drawBox3D(ctx, w, h, 0.95, 0.55, 0, rVis, 1.45, 0.25, C.gold, 'rgba(240,196,25,0.28)', cam);
      AILab.drawBox3D(ctx, w, h, 2.05, -0.45, 0, 1.45, rVis, 0.25, C.cyan, 'rgba(88,196,221,0.28)', cam);

      // Animated pulse flowing through both parallel branches (W0 and B*A)
      const u = (st.t * 0.8) % 1.0;
      AILab.drawSphere3D(ctx, w, h, [-1.4, -1.5 + u * 3.0, 0.2], 0.09, C.blue, '', cam);
      AILab.drawSphere3D(ctx, w, h, [1.5, -1.5 + u * 3.0, 0.2], 0.10, C.gold, '', cam);

      const pFrozen = AILab.project3D(-1.4, 1.25, 0, w, h, cam);
      const pLoRA = AILab.project3D(1.45, 1.45, 0, w, h, cam);
      ctx.fillStyle = C.muted; ctx.font = '600 11px "JetBrains Mono", monospace'; ctx.textAlign = 'center';
      ctx.fillText(`Frozen W₀ (${p.dim}×${p.dim})`, pFrozen.sx, pFrozen.sy);
      ctx.fillStyle = C.gold;
      ctx.fillText(`Trainable B·A (rank r=${p.rank})`, pLoRA.sx, pLoRA.sy);
      ctx.textAlign = 'left';
      AILab.draw3DHint(ctx, w, h);

      // Graph: Trainable parameter percentage vs Rank r
      const pts = [];
      for (let r = 4; r <= 128; r += 4) pts.push([r, ((2 * r) / p.dim) * 100]);
      const curPct = ((2 * p.rank) / p.dim) * 100;
      AILab.drawPlot(gr.ctx, gr.w, gr.h, {
        xMin: 4, xMax: 128, yMin: 0, yMax: Math.max(8, ((256 / p.dim) * 100) * 1.15),
        xLabel: 'Adapter Rank r', yLabel: 'Trainable Params (% of W₀)',
        series: [{ pts, color: C.gold, width: 2.6, label: `LoRA % (d=${p.dim})` }],
        markers: [{ x: p.rank, y: curPct, color: C.cyan, r: 6, label: `${curPct.toFixed(2)}%` }],
      });

      const fullP = p.dim * p.dim;
      const loraP = 2 * p.dim * p.rank;
      return {
        readout: `r = ${p.rank} · Only ${curPct.toFixed(2)}% weights trainable!`,
        metrics: [
          { k: 'Full W₀ Params', v: `${(fullP / 1e6).toFixed(1)}M` },
          { k: 'LoRA B+A Params', v: `${(loraP / 1e3).toFixed(0)}K` },
          { k: 'Compression', v: `${Math.round(fullP / loraP)}× fewer` },
          { k: 'Inference Overhead', v: '0 ms (Merged!)' },
        ],
      };
    },
  });
})();
