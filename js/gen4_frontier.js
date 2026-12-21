/*
 * Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
 * Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
 * SPDX-License-Identifier: LicenseRef-EASL-1.0
 * https://eabhisoft.github.io/eAbhiSoft/license.html
 */

/* ==========================================================================
   Generation IV — Generative Media, Alignment & Reasoning AI (Modules 12–14)
     ai-12: Diffusion Models & Rectified Flow Matching (Noise → Manifold)
     ai-13: RLHF, DPO & GRPO (Alignment, Reward Hacking & KL Tether)
     ai-14: Test-Time Compute & Chain-of-Thought Tree Search (System 2 AI)
   ========================================================================== */
(() => {
  const C = AILab.COLORS;

  /* ------------------------------------------------------------------------
     AI 12 — Diffusion Models & Rectified Flow Matching
     ------------------------------------------------------------------------ */
  // Deterministic seeded particle cloud mapping Gaussian noise -> 2-ring target manifold
  const DIFF_N = 90;
  const DIFF_PTS = [];
  for (let i = 0; i < DIFF_N; i++) {
    const a1 = (i / DIFF_N) * Math.PI * 2;
    const isOuter = i % 2 === 0;
    const rad = isOuter ? 1.45 : 0.65;
    const tx = rad * Math.cos(a1), ty = rad * Math.sin(a1);
    // Deterministic pseudo-Gaussian noise start
    const nx = Math.sin(i * 12.9898) * 1.9 + Math.cos(i * 78.233) * 0.9;
    const ny = Math.cos(i * 39.3467) * 1.9 + Math.sin(i * 11.135) * 0.9;
    DIFF_PTS.push({ nx, ny, tx, ty, col: isOuter ? C.cyan : C.gold, seed: i });
  }

  AILab.register({
    id: 'ai-12', num: 12, gen: 4, era: '2020–2026',
    title: 'Diffusion Models & Rectified Flow Matching',
    keywords: 'diffusion ddpm flow matching rectified flow stable diffusion flux sora veo denoising',
    simTitle: 'Reverse Generation: Gaussian Noise x₁ → Target Data Manifold x₀',
    graphTitle: 'Signal-to-Noise Schedule ᾱ(t) & Steps Needed (DDPM vs. Flow Matching)',
    equation: 'Flow Matching: xₜ = (1 − t)x₀ + t ε,   v_θ(xₜ, t) ≈ ε − x₀  (Straight Paths!)',
    controls: [
      { key: 'solver', label: 'Generative Trajectory', type: 'select', default: 'flow', options: [
        { value: 'flow', label: 'Rectified Flow Matching (Straight ODE — 10–20 Steps!)' },
        { value: 'ddpm', label: 'Classic DDPM Stochastic SDE (Curved Noisy — 100–1000 Steps)' },
      ]},
      { key: 'steps', label: 'Denoising Steps (NFE)', min: 4, max: 60, step: 2, default: 20, unit: 'steps' },
    ],
    insight: {
      bottleneck: 'GANs suffered unstable adversarial training and mode collapse (missing entire regions of the data distribution), while VAEs produced blurry averages.',
      breakthrough: 'Diffusion (Ho et al., 2020) reframed generation as reversing gradual Gaussian noise via small stable denoising steps. Modern Rectified Flow Matching (Stable Diffusion 3, FLUX, Sora/Veo) goes further: training a velocity field v_θ along STRAIGHT linear interpolants between noise and data—slashing inference from 1,000 steps down to 10–25!',
      formula: 'DDPM: xₜ = √ᾱₜ x₀ + √(1−ᾱₜ)ε   →   Flow: dx/dt = v_θ(x, t)',
    },
    models: [
      { name: 'DDPM & Latent Diffusion (Stable Diffusion)', year: '2020–22', impact: 'Moved diffusion into compact VAE latent space—sparking the generative art revolution.' },
      { name: 'DiT, Stable Diffusion 3 & FLUX.1 (Flow Matching)', year: '2023–25', impact: 'Replaced U-Nets with Diffusion Transformers (DiT) + straight Rectified Flow paths!' },
      { name: 'Sora, Veo, Imagen 3 & AlphaFold 3', year: '2024–26', impact: 'Scaled spacetime DiT & diffusion to photorealistic video and atomic-precision biomolecular structures.' },
    ],
    init: () => ({ t: 0 }),
    step: (st, p, dt) => { st.t += dt; },
    render: (sim, gr, st, p) => {
      const { ctx, w, h } = sim;
      AILab.clearGrid(ctx, w, h, 36);
      const isFlow = p.solver === 'flow';
      // Progress tau: 0 (pure noise) -> 1 (clean data manifold) with brief hold at end
      const cyc = (st.t * 0.34) % 1.35;
      const tau = Math.min(1.0, cyc);
      const cx = w * 0.5, cy = h * 0.52;
      const sc = Math.min(w, h) * 0.22;

      // Subtle target manifold guide rings
      ctx.strokeStyle = 'rgba(88,196,221,0.18)'; ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.arc(cx, cy, 1.45 * sc, 0, Math.PI * 2); ctx.stroke();
      ctx.strokeStyle = 'rgba(240,196,25,0.18)';
      ctx.beginPath(); ctx.arc(cx, cy, 0.65 * sc, 0, Math.PI * 2); ctx.stroke();
      ctx.setLineDash([]);

      for (const pt of DIFF_PTS) {
        // Straight trajectory for Flow Matching; curved + stochastic jitter for DDPM!
        const jitter = isFlow ? 0 : (1 - tau) * 0.38 * Math.sin(pt.seed * 3.1 + tau * 14);
        const curve = isFlow ? 0 : Math.sin(tau * Math.PI) * 0.55;
        const x = pt.nx * (1 - tau) + pt.tx * tau + curve * (-pt.ny * 0.35) + jitter;
        const y = pt.ny * (1 - tau) + pt.ty * tau + curve * (pt.nx * 0.35) + jitter * 0.7;

        // Draw faint path trace
        ctx.strokeStyle = isFlow ? 'rgba(88,196,221,0.14)' : 'rgba(252,98,85,0.14)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(cx + pt.nx * sc, cy - pt.ny * sc);
        ctx.lineTo(cx + x * sc, cy - y * sc);
        ctx.stroke();

        AILab.drawGlowDot(ctx, cx + x * sc, cy - y * sc, 4.2, pt.col);
      }

      ctx.fillStyle = isFlow ? C.cyan : C.coral;
      ctx.font = '600 11.5px "JetBrains Mono", monospace';
      ctx.fillText(isFlow ? `Rectified Flow Matching (Straight ODE) · t = ${(1 - tau).toFixed(2)} → 0` : `DDPM Reverse SDE (Curved + Stochastic) · t = ${(1 - tau).toFixed(2)} → 0`, 16, 22);

      // Right Graph: Sample Quality (FID inverted -> Fidelity) vs Denoising Steps (NFE)
      const ptsFlow = [], ptsDdpm = [];
      for (let s = 4; s <= 60; s += 2) {
        ptsFlow.push([s, 1 - Math.exp(-s / 7.5)]);
        ptsDdpm.push([s, 1 - Math.exp(-s / 28.0)]);
      }
      const curFlow = 1 - Math.exp(-p.steps / 7.5);
      const curDdpm = 1 - Math.exp(-p.steps / 28.0);
      AILab.drawPlot(gr.ctx, gr.w, gr.h, {
        xMin: 4, xMax: 60, yMin: 0, yMax: 1.08,
        xLabel: 'Function Evaluations (Denoising Steps NFE)', yLabel: 'Sample Fidelity (Normalized)',
        series: [
          { pts: ptsFlow, color: C.cyan, width: 2.7, label: 'Flow Matching' },
          { pts: ptsDdpm, color: C.coral, width: 2.3, label: 'Classic DDPM' },
        ],
        markers: [
          { x: p.steps, y: curFlow, color: C.cyan, r: 5 },
          { x: p.steps, y: curDdpm, color: C.coral, r: 5 },
        ],
      });

      return {
        readout: `Denoise Progress ${(tau * 100).toFixed(0)}% · ${p.steps} NFE`,
        metrics: [
          { k: 'Noise Level t', v: (1 - tau).toFixed(2) },
          { k: 'Path Geometry', v: isFlow ? 'STRAIGHT ODE' : 'CURVED SDE' },
          { k: `Flow Fidelity @${p.steps}`, v: `${(curFlow * 100).toFixed(1)}%` },
          { k: `DDPM Fidelity @${p.steps}`, v: `${(curDdpm * 100).toFixed(1)}%` },
        ],
      };
    },
  });

  /* ------------------------------------------------------------------------
     AI 13 — RLHF, DPO & GRPO (Alignment & Preference Optimization)
     ------------------------------------------------------------------------ */
  AILab.register({
    id: 'ai-13', num: 13, gen: 4, era: '2022–2026',
    title: 'RLHF, DPO & GRPO — Alignment & Verifiable RL',
    keywords: 'rlhf ppo dpo grpo deepseek r1 alignment kl divergence reward hacking',
    simTitle: 'Policy Shift π_θ(y|x) Toward High-Reward Responses Tethered by β·KL',
    graphTitle: 'Reward vs. KL Divergence Frontier (Goodhart’s Law & Reward Hacking!)',
    equation: 'GRPO: Aᵢ = (rᵢ − mean(r)) / std(r)   (No Critic Network — 50% Less VRAM!)',
    controls: [
      { key: 'algo', label: 'Post-Training Algorithm', type: 'select', default: 'grpo', options: [
        { value: 'grpo', label: 'GRPO (Group Relative RL — Verifiable Math/Code, No Critic!)' },
        { value: 'dpo', label: 'DPO (Direct Preference Optimization — Closed-Form, No RM!)' },
        { value: 'ppo', label: 'PPO RLHF (Actor + Critic + Reward + Ref = 4 Models)' },
      ]},
      { key: 'beta', label: 'KL Penalty Tether β', min: 0.02, max: 0.5, step: 0.02, default: 0.14, unit: '' },
      { key: 'rlStep', label: 'Optimization Intensity', min: 0.5, max: 6.0, step: 0.25, default: 2.5, unit: '√KL' },
    ],
    insight: {
      bottleneck: 'Pre-training only maximizes next-token likelihood of internet text—not helpfulness, honesty, or multi-step mathematical correctness. Classic PPO RLHF required loading 4 giant models simultaneously (Policy, Reference, Reward, Value Critic), and over-optimizing a learned reward model triggers Reward Hacking (Goodhart’s Law)!',
      breakthrough: 'DPO (2023) analytically eliminated the Reward Model via a closed-form preference loss. Then DeepSeek’s GRPO (2024–25) eliminated the expensive Critic network by sampling a group of G responses per prompt, scoring them with verifiable Math/Code unit tests, and computing group-relative advantages Aᵢ = (rᵢ − μ)/σ!',
      formula: 'max_π E[R(x,y)] − β · D_KL(π_θ ‖ π_ref)',
    },
    models: [
      { name: 'InstructGPT / ChatGPT (PPO RLHF)', year: '2022', impact: 'Turned raw base models into conversational assistants aligned with human intent.' },
      { name: 'LLaMA-3 / Zephyr / Claude (DPO & Constitutional AI)', year: '2023–25', impact: 'Replaced brittle PPO loops with stable direct preference & rubric alignment.' },
      { name: 'DeepSeek-R1 & OpenAI o1/o3 (Verifiable RL / GRPO)', year: '2024–26', impact: 'Pure RL on verifiable rewards organically birthed self-reflection ("Aha moments")!' },
    ],
    init: () => ({ t: 0 }),
    step: (st, p, dt) => { st.t += dt; },
    render: (sim, gr, st, p) => {
      const { ctx, w, h } = sim;
      // Left Plot: Base Policy π_ref vs Aligned Policy π_θ across Response Quality axis!
      const shift = Math.min(2.6, (p.rlStep * 0.45) / (0.35 + p.beta * 2.2));
      const ptsRef = [], ptsPol = [], ptsRew = [];
      for (let x = -3; x <= 4.5; x += 0.12) {
        ptsRef.push([x, Math.exp(-0.5 * x * x)]);
        ptsPol.push([x, Math.exp(-0.5 * Math.pow((x - shift) / 0.72, 2))]);
        ptsRew.push([x, 1 / (1 + Math.exp(-(x - 1.2) * 1.4))]);
      }
      AILab.drawPlot(ctx, w, h, {
        xMin: -3, xMax: 4.5, yMin: 0, yMax: 1.18,
        xLabel: 'Response Quality / Verifiable Correctness Score',
        yLabel: `Policy Distribution π_θ vs π_ref (${p.algo.toUpperCase()})`,
        series: [
          { pts: ptsRef, color: C.muted, width: 2.0, dashed: true, label: 'Base π_ref' },
          { pts: ptsRew, color: C.green, width: 1.8, dashed: true, label: 'Reward R(y)' },
          { pts: ptsPol, color: C.cyan, width: 2.8, label: `Aligned π_θ (β=${p.beta})` },
        ],
        markers: [{ x: shift, y: 1.0, color: C.gold, r: 5.5, label: `Shift +${shift.toFixed(2)}` }],
      });

      // Right Graph: Proxy Reward vs True Quality as KL Divergence increases (Goodhart's Law!)
      const ptsProxy = [], ptsTrue = [];
      for (let k = 0; k <= 6.0; k += 0.15) {
        const proxy = 0.25 + 0.78 * (1 - Math.exp(-k * 0.65));
        // True quality peaks then drops if RL over-optimizes proxy without verifiable rewards!
        const hackDrop = p.algo === 'grpo' ? 0.015 * k * k : 0.055 * Math.max(0, k - 2.2) ** 2;
        ptsProxy.push([k, proxy]);
        ptsTrue.push([k, Math.max(0.1, proxy - hackDrop)]);
      }
      const curProxy = 0.25 + 0.78 * (1 - Math.exp(-p.rlStep * 0.65));
      const curHack = p.algo === 'grpo' ? 0.015 * p.rlStep ** 2 : 0.055 * Math.max(0, p.rlStep - 2.2) ** 2;
      const curTrue = Math.max(0.1, curProxy - curHack);

      AILab.drawPlot(gr.ctx, gr.w, gr.h, {
        xMin: 0, xMax: 6, yMin: 0, yMax: 1.15,
        xLabel: 'Drift From Base Model √D_KL(π_θ ‖ π_ref)', yLabel: 'Proxy vs. True Quality (Goodhart)',
        series: [
          { pts: ptsProxy, color: C.gold, width: 2.2, dashed: true, label: 'Proxy RM Score' },
          { pts: ptsTrue, color: C.cyan, width: 2.7, label: p.algo === 'grpo' ? 'Verified True Score' : 'True Human Quality' },
        ],
        markers: [{ x: p.rlStep, y: curTrue, color: curHack > 0.18 ? C.coral : C.green, r: 6, label: curHack > 0.18 ? 'Reward Hack!' : 'Sweet Spot' }],
      });

      const memModels = p.algo === 'ppo' ? '4 Models (Heavy)' : p.algo === 'grpo' ? '2 Models (No Critic!)' : '2 Models (Offline)';
      return {
        readout: `${p.algo.toUpperCase()} · True Quality = ${(curTrue * 100).toFixed(0)}%`,
        metrics: [
          { k: 'Algorithm', v: p.algo.toUpperCase() },
          { k: 'Models in VRAM', v: memModels },
          { k: 'True Quality', v: `${(curTrue * 100).toFixed(1)}%` },
          { k: 'Reward Hacking', v: curHack > 0.18 ? 'OVER-OPTIMIZED!' : 'PROTECTED' },
        ],
      };
    },
  });

  /* ------------------------------------------------------------------------
     AI 14 — Test-Time Compute & Chain-of-Thought Tree Search (System 2 AI)
     ------------------------------------------------------------------------ */
  AILab.register({
    id: 'ai-14', num: 14, gen: 4, era: '2024–2026 Frontier',
    title: 'Test-Time Compute & Reasoning Search (System 2 AI)',
    keywords: 'test time compute reasoning o1 o3 deepseek r1 gemini thinking cot tree search system 2',
    simTitle: 'Live Reasoning Tree: Branching Thoughts, Self-Verification & Backtracking',
    graphTitle: 'New Scaling Law: Olympiad Accuracy vs. Thinking Tokens (Log Scale)',
    equation: 'P(Correct | x, Budget B) ↑ monotonically with log(Thinking Tokens B)',
    controls: [
      { key: 'budget', label: 'Thinking Token Budget (log₂)', min: 8, max: 16, step: 0.5, default: 13, unit: 'bits' },
      { key: 'strategy', label: 'Inference Search Strategy', type: 'select', default: 'rl_cot', options: [
        { value: 'rl_cot', label: 'RL Internalized CoT + Self-Verify (o1 / R1 / Gemini Thinking)' },
        { value: 'maj', label: 'Best-of-N Majority Voting (Parallel Sampling)' },
        { value: 'sys1', label: 'Standard System-1 Direct Answer (Zero Thinking)' },
      ]},
    ],
    insight: {
      bottleneck: 'Pre-training scaling is hitting the wall of finite high-quality human internet text and $1B+ training clusters—yet hard math, coding, and science problems need iterative planning rather than instant reflex guesses!',
      breakthrough: 'The Second Scaling Law (Test-Time Compute): train models via RL to spend variable thinking tokens—hypothesizing, verifying intermediate steps, catching algebraic mistakes ("Wait, let me double-check that!"), and backtracking. A smaller model thinking for 16K tokens beats a 10× larger reflex model!',
      formula: 'Intelligence = f(Pre-Train Compute, Post-Train RL, Test-Time Compute)',
    },
    models: [
      { name: 'OpenAI o1 / o3', year: '2024–25', impact: 'Demonstrated smooth log-linear accuracy scaling on AIME, Codeforces & ARC-AGI with test-time compute.' },
      { name: 'DeepSeek-R1', year: '2025', impact: 'Open-weights pure-RL reasoning model proving emergent backtracking via GRPO!' },
      { name: 'Gemini 2.5 Pro & Claude 3.7/4 Thinking', year: '2025–26', impact: 'Unified controllable thinking budgets directly into multimodal frontier models.' },
    ],
    init: () => ({ t: 0 }),
    step: (st, p, dt) => { st.t += dt; },
    render: (sim, gr, st, p) => {
      const { ctx, w, h } = sim;
      AILab.clearGrid(ctx, w, h, 36);
      const isSys1 = p.strategy === 'sys1';
      // Build visual reasoning tree (root -> level 1 -> level 2 -> verified leaf!)
      const nodes = [
        { id: 0, x: 0.5, y: 0.14, lbl: 'Prompt', state: 'ok' },
        { id: 1, x: 0.24, y: 0.38, lbl: 'Try A', state: 'dead', par: 0 },
        { id: 2, x: 0.54, y: 0.38, lbl: 'Try B', state: 'ok', par: 0 },
        { id: 3, x: 0.80, y: 0.38, lbl: 'Try C', state: 'dead', par: 0 },
        { id: 4, x: 0.18, y: 0.65, lbl: '✗ Dead End', state: 'dead', par: 1 },
        { id: 5, x: 0.44, y: 0.65, lbl: 'Check ✓', state: 'ok', par: 2 },
        { id: 6, x: 0.68, y: 0.65, lbl: 'Backtrack!', state: 'warn', par: 2 },
        { id: 7, x: 0.44, y: 0.88, lbl: 'Verified Ans ★', state: 'win', par: 5 },
      ];
      const revealCount = isSys1 ? 2 : Math.min(nodes.length, 2 + Math.floor(((st.t * 1.6) % (nodes.length + 2))));

      nodes.forEach((nd, i) => {
        if (i >= revealCount) return;
        if (nd.par !== undefined) {
          const par = nodes[nd.par];
          const col = nd.state === 'win' || nd.state === 'ok' ? C.cyan : nd.state === 'warn' ? C.gold : 'rgba(252,98,85,0.55)';
          AILab.drawVector(ctx, par.x * w, par.y * h + 16, nd.x * w, nd.y * h - 18, col, '', nd.state === 'win' ? 2.8 : 1.9);
        }
      });
      nodes.forEach((nd, i) => {
        if (i >= revealCount) return;
        const col = nd.state === 'win' ? C.green : nd.state === 'ok' ? C.cyan : nd.state === 'warn' ? C.gold : C.coral;
        const bw = nd.state === 'win' ? 116 : 86;
        AILab.drawRoundRect(ctx, nd.x * w - bw / 2, nd.y * h - 15, bw, 30, 8,
          nd.state === 'win' ? 'rgba(131,193,103,0.22)' : 'rgba(15,23,42,0.88)', col, nd.state === 'win' ? 2.4 : 1.6);
        ctx.fillStyle = col; ctx.font = '600 10.5px "JetBrains Mono", monospace'; ctx.textAlign = 'center';
        ctx.fillText(nd.lbl, nd.x * w, nd.y * h + 4);
      });
      ctx.textAlign = 'left';

      // Right Graph: Benchmark Accuracy (AIME / Hard Coding) vs Log2(Thinking Tokens)
      const ptsRl = [], ptsMaj = [], ptsSys1 = [];
      for (let b = 8; b <= 16; b += 0.5) {
        ptsRl.push([b, Math.min(96, 22 + 9.2 * (b - 8))]);
        ptsMaj.push([b, Math.min(78, 22 + 6.4 * (b - 8) - 0.18 * (b - 8) ** 2)]);
        ptsSys1.push([b, 22]);
      }
      const acc = p.strategy === 'rl_cot'
        ? Math.min(96, 22 + 9.2 * (p.budget - 8))
        : p.strategy === 'maj'
          ? Math.min(78, 22 + 6.4 * (p.budget - 8) - 0.18 * (p.budget - 8) ** 2)
          : 22;

      AILab.drawPlot(gr.ctx, gr.w, gr.h, {
        xMin: 8, xMax: 16, yMin: 0, yMax: 100,
        xLabel: 'log₂(Test-Time Thinking Tokens)  [256 → 64K]', yLabel: 'Hard Math / Code Accuracy (%)',
        series: [
          { pts: ptsRl, color: C.cyan, width: 2.8, label: 'RL CoT (o1/R1)' },
          { pts: ptsMaj, color: C.gold, width: 2.2, label: 'Majority@N' },
          { pts: ptsSys1, color: C.coral, width: 1.8, dashed: true, label: 'System-1 Reflex' },
        ],
        markers: [{ x: p.budget, y: acc, color: C.green, r: 6, label: `${acc.toFixed(0)}%` }],
      });

      const toks = Math.round(Math.pow(2, p.budget));
      return {
        readout: `Budget = ${toks.toLocaleString()} thinking tokens · Acc = ${acc.toFixed(0)}%`,
        metrics: [
          { k: 'Thinking Budget', v: `${toks.toLocaleString()} tok` },
          { k: 'Olympiad Accuracy', v: `${acc.toFixed(1)}%` },
          { k: 'Gain Over Sys-1', v: `+${(acc - 22).toFixed(0)} pts` },
          { k: 'Scaling Regime', v: isSys1 ? 'FLAT (REFLEX)' : 'TEST-TIME LOG-LINEAR' },
        ],
      };
    },
  });
})();
