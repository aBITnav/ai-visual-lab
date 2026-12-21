/*
 * Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
 * Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
 * SPDX-License-Identifier: LicenseRef-EASL-1.0
 * https://eabhisoft.github.io/eAbhiSoft/license.html
 */

/* ==========================================================================
   AI Visual Lab — Multi-Generation AI Analytical Graphs Hub
     1. Training Compute Trajectory Across AI Generations (1958–2026, Log FLOPs)
     2. Chinchilla Scaling Laws & Over-Training for Inference (Iso-FLOP Curves)
     3. Context Window Explosion & Algorithmic Unlocks (RNN → 2M+ Tokens)
     4. Intelligence-per-Dollar Pareto Shift (Dense → MoE → FP8 → Reasoning)
   ========================================================================== */
(() => {
  const C = AILab.COLORS;

  const CHARTS = [
    {
      id: 'g-compute',
      title: 'Training Compute Across AI Generations (1998–2026)',
      badge: 'Epoch Trajectory · Log₁₀ FLOPs',
      summary: 'From the Perceptron to Frontier Multimodal Reasoning Models: training compute grew slowly at Moore’s Law (~2×/2yr) until AlexNet (2012) ignited the Deep Learning GPU era (~4.5×/year — over 10 billion× more compute in 14 years!).',
      sliderLabel: 'Highlight Frontier Year',
      min: 2012, max: 2026, step: 1, default: 2025,
      render: (canvas, yr) => {
        const { ctx, w, h } = AILab.prepCanvas(canvas);
        // Historical milestones: [year, log10(FLOPs), label, color]
        const milestones = [
          { x: 1998, y: 12.2, label: 'LeNet-5', color: C.muted },
          { x: 2012, y: 17.7, label: 'AlexNet (GPU Era)', color: C.coral },
          { x: 2015, y: 19.2, label: 'ResNet-152', color: C.coral },
          { x: 2017, y: 20.1, label: 'Transformer', color: C.gold },
          { x: 2019, y: 21.5, label: 'GPT-2 / BERT', color: C.gold },
          { x: 2020, y: 23.5, label: 'GPT-3 (175B)', color: C.cyan },
          { x: 2022, y: 23.8, label: 'Chinchilla', color: C.cyan },
          { x: 2023, y: 25.3, label: 'GPT-4 / Gemini', color: C.purple, dy: 14 },
          { x: 2024, y: 25.6, label: 'LLaMA-3 405B', color: C.green, dy: -8 },
          { x: 2025, y: 26.2, label: 'Frontier Reasoning', color: C.gold, dy: -10 },
        ];
        // Trend lines: Moore's Law (0.15 dec/yr) vs Deep Learning Era (0.65 dec/yr)
        const moore = [], dlEra = [];
        for (let x = 1998; x <= 2026; x += 1) {
          moore.push([x, 12.2 + (x - 1998) * 0.16]);
          if (x >= 2012) dlEra.push([x, 17.7 + (x - 2012) * 0.65]);
        }
        AILab.drawPlot(ctx, w, h, {
          xMin: 1998, xMax: 2026, yMin: 11, yMax: 27.5,
          xLabel: 'Year (Generation Transition)', yLabel: 'log₁₀(Training Compute in FLOPs)',
          vLines: [{ x: yr, color: C.gold, label: `${yr}` }],
          series: [
            { pts: moore, color: 'rgba(148,163,184,0.55)', width: 1.8, dashed: true, label: 'Moore’s Law (~2×/2yr)' },
            { pts: dlEra, color: C.cyan, width: 2.5, label: 'Deep Learning Era (~4.5×/yr!)' },
          ],
          markers: milestones.map((m) => ({
            x: m.x, y: m.y, color: m.x <= yr ? m.color : 'rgba(148,163,184,0.28)',
            r: m.x <= yr ? 5.5 : 3.5, label: m.label, dy: m.dy,
          })),
        });
      },
    },
    {
      id: 'g-chinchilla',
      title: 'Chinchilla Scaling Laws: Iso-FLOP Loss vs. Model Size',
      badge: 'Scaling Law · L(N, D) = E + A/N^α + B/D^β',
      summary: 'For a fixed training compute budget C ≈ 6 N D, there is a unique optimal balance between parameters N and training tokens D (~20 tokens/param). Modern models deliberately OVER-TRAIN smaller N (e.g., LLaMA-3 8B on 15T tokens) to make inference drastically cheaper!',
      sliderLabel: 'Training Compute Budget log₁₀(C FLOPs)',
      min: 21, max: 26, step: 0.25, default: 23.5,
      render: (canvas, logC) => {
        const { ctx, w, h } = AILab.prepCanvas(canvas);
        // Chinchilla empirical loss: L(N, D) = 1.69 + 406.4 / N^0.34 + 410.7 / D^0.28
        const evalLoss = (logN, lC) => {
          const N = Math.pow(10, logN);
          const D = Math.pow(10, lC) / (6 * N);
          if (D < 1e7) return 5.5;
          return 1.69 + 406.4 / Math.pow(N, 0.34) + 410.7 / Math.pow(D, 0.28);
        };
        const makeCurve = (lC) => {
          const pts = [];
          let bestN = 9, bestL = 99;
          for (let ln = 7.5; ln <= 12.0; ln += 0.08) {
            const L = evalLoss(ln, lC);
            if (L < 4.5) pts.push([ln, L]);
            if (L < bestL) { bestL = L; bestN = ln; }
          }
          return { pts, bestN, bestL };
        };
        const cLow = makeCurve(22.0);
        const cCur = makeCurve(logC);
        const cHigh = makeCurve(25.5);

        AILab.drawPlot(ctx, w, h, {
          xMin: 7.5, xMax: 12.0, yMin: 1.65, yMax: 3.6,
          xLabel: 'log₁₀(Model Parameters N)   [8=100M, 10=10B, 11=100B, 12=1T]',
          yLabel: 'Validation Cross-Entropy Loss L(N, D)',
          hLines: [{ y: 1.69, color: C.green, label: 'Irreducible Language Entropy E ≈ 1.69' }],
          series: [
            { pts: cLow.pts, color: 'rgba(252,98,85,0.55)', width: 1.8, dashed: true, label: '10²² FLOPs' },
            { pts: cHigh.pts, color: 'rgba(131,193,103,0.65)', width: 1.8, dashed: true, label: '10²⁵·⁵ FLOPs' },
            { pts: cCur.pts, color: C.cyan, width: 2.9, label: `Active 10^${logC.toFixed(1)} FLOPs` },
          ],
          markers: [
            { x: cCur.bestN, y: cCur.bestL, color: C.gold, r: 6.5, label: `Chinchilla Opt: ${(Math.pow(10, cCur.bestN) / 1e9).toFixed(1)}B` },
          ],
        });
      },
    },
    {
      id: 'g-context',
      title: 'Context Window Explosion Across AI Generations',
      badge: 'Long-Context · 64 → 2,000,000+ Tokens',
      summary: 'Watch effective working memory jump by 30,000× across four generations—each leap unlocked by a specific optimization: Self-Attention (2017) → RoPE (2021) → FlashAttention + GQA (2023) → Ring Attention / MLA / Hybrid SSMs (2024–26)!',
      sliderLabel: 'Inspect Generation Cutoff Year',
      min: 2016, max: 2026, step: 1, default: 2026,
      render: (canvas, yr) => {
        const { ctx, w, h } = AILab.prepCanvas(canvas);
        const pts = [
          { x: 2015, y: Math.log10(128), label: 'LSTM (~128)', col: C.coral },
          { x: 2018, y: Math.log10(512), label: 'BERT (512)', col: C.gold },
          { x: 2020, y: Math.log10(2048), label: 'GPT-3 (2K)', col: C.gold },
          { x: 2022, y: Math.log10(8192), label: 'FlashAttn (8K)', col: C.cyan },
          { x: 2023, y: Math.log10(100000), label: 'Claude 2 (100K)', col: C.purple, dy: 14 },
          { x: 2024, y: Math.log10(128000), label: 'LLaMA-3 / MLA', col: C.green, dy: -9 },
          { x: 2025, y: Math.log10(2000000), label: 'Gemini (2M!)', col: C.cyan, dy: -8 },
        ];
        const visible = pts.filter((p) => p.x <= yr);
        AILab.drawPlot(ctx, w, h, {
          xMin: 2014, xMax: 2026.5, yMin: 1.5, yMax: 6.8,
          xLabel: 'Year', yLabel: 'log₁₀(Context Window Tokens)  [3=1K, 5=100K, 6=1M]',
          series: [{ pts: visible.map((p) => [p.x, p.y]), color: C.cyan, width: 2.6, label: 'Max Production Context' }],
          markers: pts.map((p) => ({
            x: p.x, y: p.y, color: p.x <= yr ? p.col : 'rgba(148,163,184,0.25)',
            r: p.x <= yr ? 6 : 3.5, label: p.label, dy: p.dy,
          })),
        });
      },
    },
    {
      id: 'g-efficiency',
      title: 'Pareto Frontier Collapse: Intelligence per Dollar (2022–2026)',
      badge: 'Systems Optimization · ~100× Cost Drop',
      summary: 'Thanks to Sparse MoE (active FLOPs ≪ total params), FP8/INT4 quantization, GQA/MLA KV-Cache compression, and Speculative Decoding, GPT-4-level intelligence became ~100× cheaper in under 3 years!',
      sliderLabel: 'Target Quality Threshold (MMLU-Pro / Coding Index)',
      min: 55, max: 92, step: 1, default: 80,
      render: (canvas, thresh) => {
        const { ctx, w, h } = AILab.prepCanvas(canvas);
        // Frontier Pareto curves: x = log10(cost $ per 1M output tokens), y = Capability Index
        const f2023 = [[-0.5, 48], [0.0, 58], [0.6, 70], [1.2, 79], [1.78, 84]];
        const f2024 = [[-1.0, 56], [-0.4, 68], [0.2, 78], [0.8, 85], [1.3, 88]];
        const f2026 = [[-1.3, 66], [-0.7, 79], [-0.1, 87], [0.5, 92], [1.0, 95]];
        AILab.drawPlot(ctx, w, h, {
          xMin: -1.5, xMax: 2.0, yMin: 40, yMax: 98,
          xLabel: 'log₁₀(Inference Cost $ / 1M Tokens)   [−1=$0.10, 0=$1, 1=$10, 2=$100]',
          yLabel: 'Composite Reasoning & Coding Capability',
          hLines: [{ y: thresh, color: C.gold, label: `Target Capability = ${thresh}` }],
          series: [
            { pts: f2023, color: C.coral, width: 2.2, dashed: true, label: '2023 Dense Era' },
            { pts: f2024, color: C.purple, width: 2.4, label: '2024 GQA / FlashAttn' },
            { pts: f2026, color: C.cyan, width: 2.9, label: '2025–26 MoE + MLA + RL' },
          ],
          markers: [
            { x: 1.78, y: 84, color: C.coral, r: 5, label: 'GPT-4 (2023)', dy: -8 },
            { x: -0.65, y: 80, color: C.cyan, r: 6, label: 'MoE Flash/Mini (~100× cheaper!)', dy: 16 },
            { x: 0.5, y: 92, color: C.gold, r: 6, label: 'Reasoning Frontier', dy: -8 },
          ],
        });
      },
    },
  ];

  AILab.genCharts = CHARTS;
})();
