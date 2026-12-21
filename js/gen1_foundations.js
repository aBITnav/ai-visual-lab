/*
 * Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
 * Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
 * SPDX-License-Identifier: LicenseRef-EASL-1.0
 * https://eabhisoft.github.io/eAbhiSoft/license.html
 */

/* ==========================================================================
   Generation I — Foundations & Classical Deep Learning (Modules 01–04)
     ai-01: Linear & Logistic Regression + Gradient Descent
     ai-02: Deep Neural Networks (DNN / MLP) & Backpropagation
     ai-03: Convolutional Neural Networks (CNN) & Feature Maps
     ai-04: Recurrent Neural Networks (RNN), LSTM & Vanishing Gradients
   ========================================================================== */
(() => {
  const C = AILab.COLORS;

  /* ------------------------------------------------------------------------
     AI 01 — Linear & Logistic Regression + Gradient Descent
     ------------------------------------------------------------------------ */
  const REG_PTS = [
    [-3.2, -2.4, 0], [-2.5, -1.5, 0], [-1.8, -1.6, 0], [-1.2, -0.7, 0], [-0.5, -0.4, 0],
    [0.2, 0.5, 1], [0.9, 0.8, 1], [1.5, 1.8, 1], [2.2, 1.9, 1], [2.9, 2.7, 1], [3.5, 3.1, 1],
  ];

  AILab.register({
    id: 'ai-01', num: 1, gen: 1, era: '1950s–1980s',
    title: 'Linear & Logistic Regression + Gradient Descent',
    keywords: 'linear logistic regression gradient descent mse cross entropy ridge l2',
    simTitle: 'Live Iterative Gradient Descent Fit & Residual Forces',
    graphTitle: 'Convex Loss Convergence L(w, b) vs. Training Step',
    equation: 'θ ← θ − η ∇_θ L(θ),   L_MSE = (1/N)Σ(ŷᵢ − yᵢ)² + λ‖w‖²',
    controls: [
      { key: 'mode', label: 'Regression Objective', type: 'select', default: 'linear', options: [
        { value: 'linear', label: 'Linear Regression (MSE + L2 Ridge)' },
        { value: 'logistic', label: 'Logistic Regression (Sigmoid + Cross-Entropy)' },
      ]},
      { key: 'lr', label: 'Learning Rate η', min: 0.01, max: 0.28, step: 0.01, default: 0.08, unit: '', resetOnChange: true },
      { key: 'lambda', label: 'L2 Regularization λ', min: 0.0, max: 1.5, step: 0.05, default: 0.05, unit: '', resetOnChange: true },
    ],
    insight: {
      bottleneck: 'Rule-based expert systems required humans to hand-code every heuristic and collapsed on noisy real-world measurements.',
      breakthrough: 'Frame learning as continuous differentiable optimization: define a smooth scalar loss L(θ) measuring prediction error, and iteratively step downhill along −∇L(θ). For Linear & Logistic Regression, L(θ) is strictly convex—guaranteeing a unique global minimum!',
      formula: 'Linear: ŷ = wx + b   |   Logistic: p = σ(wx + b) = 1 / (1 + e^{−(wx+b)})',
    },
    models: [
      { name: 'Ordinary Least Squares (Gauss / Legendre)', year: '1805', impact: 'Closed-form normal equation (XᵀX)⁻¹Xᵀy & statistical estimation.' },
      { name: 'Perceptron (Rosenblatt)', year: '1958', impact: 'First hardware trainable linear classifier—launched neural computing.' },
      { name: 'Logistic Regression & GLMs (Cox / Nelder)', year: '1958–72', impact: 'Probabilistic classification foundation still used in final softmax heads of every LLM!' },
    ],
    init: () => ({ t: 0, w: -0.9, b: 1.5, step: 0, lossHist: [], accTimer: 0 }),
    step: (st, p, dt) => {
      st.t += dt;
      st.accTimer += dt;
      if (st.accTimer < 0.055) return;
      st.accTimer = 0;
      const N = REG_PTS.length;
      let gw = 0, gb = 0, loss = 0;
      for (const [x, y, cls] of REG_PTS) {
        if (p.mode === 'linear') {
          const pred = st.w * x + st.b;
          const err = pred - y;
          loss += (err * err) / N;
          gw += (2 / N) * err * x;
          gb += (2 / N) * err;
        } else {
          const z = st.w * x + st.b;
          const prob = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
          loss -= (cls * Math.log(prob + 1e-6) + (1 - cls) * Math.log(1 - prob + 1e-6)) / N;
          gw += ((prob - cls) * x) / N;
          gb += (prob - cls) / N;
        }
      }
      loss += p.lambda * st.w * st.w;
      gw += 2 * p.lambda * st.w;
      st.w = Math.max(-5, Math.min(5, st.w - p.lr * gw));
      st.b = Math.max(-4, Math.min(4, st.b - p.lr * gb));
      st.step++;
      st.lossHist.push([st.step, Math.min(8, loss)]);
      if (st.lossHist.length > 140) st.lossHist.shift();
    },
    render: (sim, gr, st, p) => {
      const { ctx, w, h } = sim;
      AILab.clearGrid(ctx, w, h, 36);
      const isLin = p.mode === 'linear';
      const pad = { l: 52, r: 24, t: 32, b: 36 };
      const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
      const mx = (x) => pad.l + ((x + 4) / 8) * pw;
      const my = (y) => isLin ? pad.t + ph - ((y + 3.5) / 7) * ph : pad.t + ph - ((y + 0.12) / 1.24) * ph;

      // Axes
      ctx.strokeStyle = C.axis; ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(pad.l, my(isLin ? 0 : 0.5)); ctx.lineTo(pad.l + pw, my(isLin ? 0 : 0.5));
      ctx.moveTo(mx(0), pad.t); ctx.lineTo(mx(0), pad.t + ph);
      ctx.stroke();

      // Predicted curve
      ctx.save();
      ctx.strokeStyle = C.cyan; ctx.lineWidth = 2.8;
      ctx.shadowColor = C.cyan; ctx.shadowBlur = 9;
      ctx.beginPath();
      for (let i = 0; i <= 80; i++) {
        const x = -3.8 + (i / 80) * 7.6;
        const y = isLin ? st.w * x + st.b : 1 / (1 + Math.exp(-(st.w * x + st.b)));
        const px = mx(x), py = Math.max(pad.t, Math.min(pad.t + ph, my(y)));
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();

      // Data points + residual spring pulls
      for (const [x, y, cls] of REG_PTS) {
        const target = isLin ? y : cls;
        const pred = isLin ? st.w * x + st.b : 1 / (1 + Math.exp(-(st.w * x + st.b)));
        const px = mx(x), py = my(target), ppy = Math.max(pad.t, Math.min(pad.t + ph, my(pred)));
        ctx.strokeStyle = 'rgba(252,98,85,0.55)'; ctx.lineWidth = 1.6; ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(px, ppy); ctx.stroke(); ctx.setLineDash([]);
        AILab.drawGlowDot(ctx, px, py, 6, cls ? C.gold : C.coral, '#fff');
      }

      ctx.fillStyle = C.gold; ctx.font = '600 11px "JetBrains Mono", monospace';
      ctx.fillText(isLin ? `ŷ = ${st.w.toFixed(2)}x + ${st.b.toFixed(2)}` : `P(y=1) = σ(${st.w.toFixed(2)}x + ${st.b.toFixed(2)})`, pad.l + 8, pad.t + 16);

      const x0 = st.lossHist.length ? st.lossHist[0][0] : 0;
      const curLoss = st.lossHist.length ? st.lossHist[st.lossHist.length - 1][1] : 0;
      AILab.drawPlot(gr.ctx, gr.w, gr.h, {
        xMin: x0, xMax: Math.max(x0 + 30, st.step), yMin: 0, yMax: isLin ? 6.0 : 2.2,
        xLabel: 'Gradient Descent Step', yLabel: isLin ? 'MSE + L2 Loss' : 'Binary Cross-Entropy',
        series: [{ pts: st.lossHist, color: C.gold, width: 2.5, label: 'Loss L(θ)' }],
        markers: [{ x: st.step, y: curLoss, color: C.cyan, r: 5 }],
      });

      return {
        readout: `Step ${st.step} · Loss = ${curLoss.toFixed(3)}`,
        metrics: [
          { k: 'Slope w', v: st.w.toFixed(3) },
          { k: 'Bias b', v: st.b.toFixed(3) },
          { k: 'Current Loss', v: curLoss.toFixed(4) },
          { k: 'Convexity', v: 'GLOBAL MIN GUARANTEED' },
        ],
      };
    },
  });

  /* ------------------------------------------------------------------------
     AI 02 — Deep Neural Networks (DNN / MLP) & Backpropagation
     ------------------------------------------------------------------------ */
  AILab.register({
    id: 'ai-02', num: 2, gen: 1, era: '1986–2015',
    title: 'Deep Neural Networks (DNN) & Backpropagation',
    keywords: 'dnn mlp backpropagation relu sigmoid vanishing gradient residual resnet',
    simTitle: 'Forward Activation Wave & Reverse-Mode Backprop Gradient Pulse',
    graphTitle: 'Gradient Magnitude ‖∂L/∂h⁽ˡ⁾‖ Across Layers (Sigmoid vs ReLU vs ResNet)',
    equation: '∂L/∂W⁽ˡ⁾ = δ⁽ˡ⁾ (h⁽ˡ⁻¹⁾)ᵀ,   h⁽ˡ⁺¹⁾ = h⁽ˡ⁾ + F(h⁽ˡ⁾)',
    controls: [
      { key: 'act', label: 'Activation / Skip Design', type: 'select', default: 'resnet', options: [
        { value: 'sigmoid', label: 'Classic Sigmoid (max σ′ = 0.25 → Vanishing!)' },
        { value: 'relu', label: 'ReLU (Piecewise Linear → Unattenuated Flow)' },
        { value: 'resnet', label: 'Residual Skip Connection h + F(h) (Gradient Highway!)' },
      ]},
      { key: 'depth', label: 'Network Depth (Layers L)', min: 4, max: 20, step: 1, default: 12, unit: 'layers' },
      { key: 'speed', label: 'Pulse Speed', min: 0.4, max: 2.2, step: 0.1, default: 1.0, unit: '×' },
    ],
    insight: {
      bottleneck: 'Linear models fail on XOR and tangled manifolds, while stacking naive Sigmoid layers multiplies derivatives ≤ 0.25 at every step—crushing early-layer gradients to 0.25¹² ≈ 10⁻⁸ (Vanishing Gradients)!',
      breakthrough: 'Three landmark optimizations unlocked deep learning: (1) Backpropagation (chain-rule reverse-mode autodiff), (2) ReLU non-saturating activations, and (3) Residual Skip Connections (y = x + F(x)), whose derivative (1 + F′) creates an unobstructed gradient superhighway to 1000+ layers!',
      formula: '∂y/∂x = I + ∂F(x)/∂x   (Skip connection guarantees gradient ≥ I)',
    },
    models: [
      { name: 'Backprop MLP (Rumelhart, Hinton & Williams)', year: '1986', impact: 'Made multi-layer representation learning tractable via reverse-mode autodiff.' },
      { name: 'ResNet-152 (He et al.)', year: '2015', impact: 'Identity skip connections solved degradation—now universal inside EVERY Transformer block!' },
      { name: 'SwiGLU / GeLU Feed-Forward Blocks', year: '2020+', impact: 'Modern gated MLP blocks carrying ~2/3 of parameters in LLaMA, Gemini & Claude.' },
    ],
    init: () => ({ t: 0 }),
    step: (st, p, dt) => { st.t += dt * p.speed; },
    render: (sim, gr, st, p) => {
      const { ctx, w, h } = sim;
      AILab.clearGrid(ctx, w, h, 36);
      const layers = [3, 5, 5, 4, 2];
      const xs = layers.map((_, i) => w * 0.12 + (i / (layers.length - 1)) * w * 0.76);
      const cycle = st.t % 3.2;
      const isFwd = cycle < 1.6;
      const wavePos = isFwd ? (cycle / 1.6) * (layers.length - 1) : (1 - (cycle - 1.6) / 1.6) * (layers.length - 1);

      // Compute node positions
      const pos = layers.map((cnt, li) => {
        const arr = [];
        for (let k = 0; k < cnt; k++) {
          const y = h * 0.52 + (k - (cnt - 1) / 2) * Math.min(54, (h * 0.68) / cnt);
          arr.push([xs[li], y]);
        }
        return arr;
      });

      // Connections with animated forward (cyan) or backward gradient (gold/coral) pulse
      for (let li = 0; li < layers.length - 1; li++) {
        const dist = Math.abs(wavePos - (li + 0.5));
        const pulse = Math.exp(-dist * dist * 4.5);
        // Attenuate backward gradient visually for Sigmoid!
        const backAtten = (!isFwd && p.act === 'sigmoid') ? Math.pow(0.45, layers.length - 1 - li) : 1.0;
        for (const [x1, y1] of pos[li]) {
          for (const [x2, y2] of pos[li + 1]) {
            ctx.strokeStyle = isFwd
              ? `rgba(88, 196, 221, ${0.12 + 0.65 * pulse})`
              : `rgba(252, 98, 85, ${(0.10 + 0.72 * pulse) * backAtten})`;
            ctx.lineWidth = 1.0 + 1.4 * pulse * backAtten;
            ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
          }
        }
      }

      // Residual Skip Arc if ResNet mode!
      if (p.act === 'resnet') {
        ctx.save();
        ctx.strokeStyle = C.gold; ctx.lineWidth = 2.6;
        ctx.shadowColor = C.gold; ctx.shadowBlur = 10;
        ctx.beginPath();
        ctx.moveTo(xs[1], h * 0.22);
        ctx.quadraticCurveTo((xs[1] + xs[3]) / 2, h * 0.06, xs[3], h * 0.22);
        ctx.stroke();
        ctx.fillStyle = C.gold; ctx.font = '600 11px "JetBrains Mono", monospace'; ctx.textAlign = 'center';
        ctx.fillText('Residual Skip Highway: y = x + F(x)', (xs[1] + xs[3]) / 2, h * 0.12);
        ctx.restore();
      }

      // Neurons
      pos.forEach((layer, li) => {
        const d = Math.abs(wavePos - li);
        const glow = Math.exp(-d * d * 5);
        const col = isFwd ? C.cyan : (p.act === 'sigmoid' && li < 2 ? C.muted : C.coral);
        layer.forEach(([x, y]) => AILab.drawGlowDot(ctx, x, y, 7 + glow * 3.5, col, '#eef2ff'));
      });

      ctx.fillStyle = isFwd ? C.cyan : C.coral;
      ctx.font = '600 11.5px "JetBrains Mono", monospace';
      ctx.fillText(isFwd ? '→ FORWARD PASS: Computing Activations h⁽ˡ⁾' : '← BACKPROP PASS: Propagating Gradients ∂L/∂W⁽ˡ⁾', 16, h - 14);

      // Graph: Gradient norm vs depth from output back to layer 1
      const ptsSig = [], ptsRelu = [], ptsRes = [];
      for (let l = 1; l <= p.depth; l++) {
        const stepsBack = p.depth - l;
        ptsSig.push([l, Math.pow(0.42, stepsBack)]);
        ptsRelu.push([l, Math.pow(0.91, stepsBack)]);
        ptsRes.push([l, 0.88 + 0.12 * Math.cos(l * 0.4)]);
      }
      AILab.drawPlot(gr.ctx, gr.w, gr.h, {
        xMin: 1, xMax: p.depth, yMin: 0, yMax: 1.15,
        xLabel: 'Layer Index l (Input 1 → Output L)', yLabel: 'Relative Gradient Norm ‖∂L/∂h⁽ˡ⁾‖',
        series: [
          { pts: ptsSig, color: C.coral, width: p.act === 'sigmoid' ? 3.0 : 1.6, dashed: p.act !== 'sigmoid', label: 'Sigmoid (Vanishes)' },
          { pts: ptsRelu, color: C.cyan, width: p.act === 'relu' ? 3.0 : 1.6, dashed: p.act !== 'relu', label: 'ReLU' },
          { pts: ptsRes, color: C.gold, width: p.act === 'resnet' ? 3.0 : 1.6, dashed: p.act !== 'resnet', label: 'ResNet Skip' },
        ],
      });

      const earlyGrad = p.act === 'sigmoid' ? Math.pow(0.42, p.depth - 1) : p.act === 'relu' ? Math.pow(0.91, p.depth - 1) : 0.96;
      return {
        readout: isFwd ? 'Forward Pass' : `Backprop · Layer-1 Grad = ${earlyGrad.toExponential(1)}`,
        metrics: [
          { k: 'Depth L', v: `${p.depth} layers` },
          { k: 'Layer-1 Grad Norm', v: earlyGrad < 0.01 ? earlyGrad.toExponential(1) : earlyGrad.toFixed(2) },
          { k: 'Active Phase', v: isFwd ? 'FORWARD' : 'BACKPROP' },
          { k: 'Trainability', v: earlyGrad < 0.05 ? 'VANISHING!' : 'HEALTHY FLOW' },
        ],
      };
    },
  });

  /* ------------------------------------------------------------------------
     AI 03 — Convolutional Neural Networks (CNN) & Feature Maps
     ------------------------------------------------------------------------ */
  const KERNELS = {
    edge_v: { name: 'Vertical Edge (Sobel)', k: [[-1,0,1],[-2,0,2],[-1,0,1]] },
    edge_h: { name: 'Horizontal Edge', k: [[-1,-2,-1],[0,0,0],[1,2,1]] },
    sharpen: { name: 'Laplacian Sharpen', k: [[0,-1,0],[-1,5,-1],[0,-1,0]] },
    blur: { name: 'Gaussian Smooth', k: [[1,2,1],[2,4,2],[1,2,1]].map((r) => r.map((v) => v / 16)) },
  };
  // 8x8 stylized 'A' / geometric shape input image
  const IMG8 = [
    [0,0,0,1,1,0,0,0],
    [0,0,1,1,1,1,0,0],
    [0,1,1,0,0,1,1,0],
    [0,1,1,1,1,1,1,0],
    [0,1,1,1,1,1,1,0],
    [0,1,1,0,0,1,1,0],
    [0,1,1,0,0,1,1,0],
    [0,0,0,0,0,0,0,0],
  ];

  AILab.register({
    id: 'ai-03', num: 3, gen: 1, era: '1989–2017',
    title: 'Convolutional Neural Networks (CNN) & Weight Sharing',
    keywords: 'cnn convolution kernel receptive field translation equivariance alexnet lenet',
    simTitle: 'Sliding 3×3 Convolution Kernel → Live Feature Map Activation',
    graphTitle: 'Parameter Efficiency: Dense MLP O(H²W²) vs. CNN O(K²C²)',
    equation: '(I * K)[i,j] = Σₘ Σₙ I[i+m, j+n] · K[m,n]',
    controls: [
      { key: 'kernel', label: 'Learned 3×3 Filter', type: 'select', default: 'edge_v', options: [
        { value: 'edge_v', label: 'Sobel Vertical Edge Detector' },
        { value: 'edge_h', label: 'Sobel Horizontal Edge Detector' },
        { value: 'sharpen', label: 'Laplacian High-Pass Sharpen' },
        { value: 'blur', label: 'Gaussian Low-Pass Blur' },
      ]},
      { key: 'speed', label: 'Kernel Scan Speed', min: 0.4, max: 3.0, step: 0.1, default: 1.3, unit: '×' },
      { key: 'imgSize', label: 'Compare Image Size H×H', min: 32, max: 256, step: 16, default: 128, unit: 'px' },
    ],
    insight: {
      bottleneck: 'Flattening a 224×224 RGB image into a Dense MLP layer of 1,000 neurons requires 150 MILLION weights in the very first layer—and learns a cat at top-left completely separately from a cat at bottom-right!',
      breakthrough: 'Inductive bias of Spatial Locality + Translation Equivariance: slide a tiny shared 3×3 filter across the entire image! Weight sharing slashes parameters by 10,000× while hierarchical stacking builds Edges → Textures → Parts → Objects.',
      formula: 'Params_CNN = K² · C_in · C_out   (100% independent of image resolution H×W!)',
    },
    models: [
      { name: 'LeNet-5 (Yann LeCun)', year: '1989/98', impact: 'First practical end-to-end backprop CNN reading handwritten bank checks.' },
      { name: 'AlexNet (Krizhevsky, Sutskever & Hinton)', year: '2012', impact: 'Crushed ImageNet by >10% on 2× GTX 580 GPUs—sparking the modern Deep Learning boom!' },
      { name: 'ResNet / ConvNeXt / YOLO', year: '2015–2024', impact: 'Backbone of computer vision, medical imaging, and real-time autonomous perception.' },
    ],
    init: () => ({ t: 0 }),
    step: (st, p, dt) => { st.t += dt * p.speed; },
    render: (sim, gr, st, p) => {
      const { ctx, w, h } = sim;
      AILab.clearGrid(ctx, w, h, 36);
      const K = KERNELS[p.kernel].k;
      const cell = Math.min(w * 0.044, h * 0.075, 28);
      const stepIdx = Math.floor(st.t * 4.5) % 36;
      const kr = Math.floor(stepIdx / 6), kc = stepIdx % 6;

      // Left: 8x8 Input Grid
      const ox1 = w * 0.07, oy1 = h * 0.52 - 4 * cell;
      ctx.fillStyle = C.muted; ctx.font = '600 11px "JetBrains Mono", monospace';
      ctx.fillText('Input Image (8×8)', ox1, oy1 - 12);
      for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
          const v = IMG8[r][c];
          ctx.fillStyle = v ? 'rgba(88,196,221,0.75)' : 'rgba(15,23,42,0.9)';
          ctx.fillRect(ox1 + c * cell, oy1 + r * cell, cell - 2, cell - 2);
        }
      }
      // Highlight active 3x3 receptive field window
      ctx.strokeStyle = C.gold; ctx.lineWidth = 2.6;
      ctx.strokeRect(ox1 + kc * cell - 1, oy1 + kr * cell - 1, 3 * cell, 3 * cell);

      // Center: 3x3 Kernel Matrix
      const kx = w * 0.48 - 1.5 * cell, ky = h * 0.52 - 1.5 * cell;
      ctx.fillStyle = C.gold; ctx.fillText('3×3 Filter', kx, ky - 12);
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          const kv = K[r][c];
          ctx.fillStyle = kv > 0 ? 'rgba(131,193,103,0.35)' : kv < 0 ? 'rgba(252,98,85,0.35)' : 'rgba(30,41,59,0.8)';
          ctx.fillRect(kx + c * cell, ky + r * cell, cell - 2, cell - 2);
          ctx.fillStyle = C.white; ctx.font = '600 10px "JetBrains Mono", monospace'; ctx.textAlign = 'center';
          ctx.fillText(Math.abs(kv) < 1 && kv !== 0 ? kv.toFixed(1) : String(kv), kx + (c + 0.5) * cell, ky + (r + 0.62) * cell);
        }
      }
      ctx.textAlign = 'left';

      // Right: 6x6 Output Feature Map
      const ox2 = w * 0.67, oy2 = h * 0.52 - 3 * cell;
      ctx.fillStyle = C.cyan; ctx.font = '600 11px "JetBrains Mono", monospace';
      ctx.fillText('Feature Map (6×6)', ox2, oy2 - 12);
      let activeOut = 0;
      for (let r = 0; r < 6; r++) {
        for (let c = 0; c < 6; c++) {
          let acc = 0;
          for (let m = 0; m < 3; m++) for (let n = 0; n < 3; n++) acc += IMG8[r + m][c + n] * K[m][n];
          if (r === kr && c === kc) activeOut = acc;
          const norm = Math.min(1, Math.abs(acc) / 3.5);
          ctx.fillStyle = acc > 0.05
            ? `rgba(88, 196, 221, ${0.18 + 0.8 * norm})`
            : acc < -0.05
              ? `rgba(252, 98, 85, ${0.18 + 0.8 * norm})`
              : 'rgba(15, 23, 42, 0.9)';
          ctx.fillRect(ox2 + c * cell, oy2 + r * cell, cell - 2, cell - 2);
        }
      }
      ctx.strokeStyle = C.gold; ctx.lineWidth = 2.4;
      ctx.strokeRect(ox2 + kc * cell - 1, oy2 + kr * cell - 1, cell, cell);

      // Connecting rays
      AILab.drawVector(ctx, ox1 + (kc + 3) * cell, oy1 + (kr + 1.5) * cell, kx - 4, h * 0.52, 'rgba(240,196,25,0.65)', '', 1.6);
      AILab.drawVector(ctx, kx + 3 * cell + 4, h * 0.52, ox2 + kc * cell - 2, oy2 + (kr + 0.5) * cell, 'rgba(88,196,221,0.75)', '', 1.6);

      // Graph: Log10 parameter count Dense MLP vs CNN as resolution H grows
      const ptsMlp = [], ptsCnn = [];
      for (let H = 16; H <= 256; H += 16) {
        const pMlp = H * H * 3 * 512;
        const pCnn = 9 * 3 * 64; // constant!
        ptsMlp.push([H, Math.log10(pMlp)]);
        ptsCnn.push([H, Math.log10(pCnn)]);
      }
      const curMlp = p.imgSize * p.imgSize * 3 * 512;
      const curCnn = 9 * 3 * 64;
      AILab.drawPlot(gr.ctx, gr.w, gr.h, {
        xMin: 16, xMax: 256, yMin: 2.5, yMax: 8.5,
        xLabel: 'Input Image Width H (pixels)', yLabel: 'log₁₀(Layer Parameters)',
        series: [
          { pts: ptsMlp, color: C.coral, width: 2.4, label: 'Dense MLP O(H²)' },
          { pts: ptsCnn, color: C.cyan, width: 2.6, label: '3×3 CNN O(1)' },
        ],
        markers: [
          { x: p.imgSize, y: Math.log10(curMlp), color: C.coral, r: 5 },
          { x: p.imgSize, y: Math.log10(curCnn), color: C.cyan, r: 5 },
        ],
      });

      return {
        readout: `Patch (${kr},${kc}) → Activation = ${activeOut.toFixed(2)}`,
        metrics: [
          { k: 'Kernel Output', v: activeOut.toFixed(2) },
          { k: 'MLP Params (H)', v: `${(curMlp / 1e6).toFixed(1)}M` },
          { k: 'CNN Params (3×3)', v: `${curCnn.toLocaleString()} (Const!)` },
          { k: 'Savings Factor', v: `${Math.round(curMlp / curCnn).toLocaleString()}×` },
        ],
      };
    },
  });

  /* ------------------------------------------------------------------------
     AI 04 — Recurrent Neural Networks (RNN), LSTM & Vanishing Gradients
     ------------------------------------------------------------------------ */
  AILab.register({
    id: 'ai-04', num: 4, gen: 1, era: '1997–2016',
    title: 'RNN, LSTM Cell Highway & Sequential Bottleneck',
    keywords: 'rnn lstm gru recurrent vanishing gradient bptt sequence memory',
    simTitle: 'Unrolled Sequence Chain: Vanilla RNN vs. LSTM Additive Cell State c_t',
    graphTitle: 'Long-Range Memory Retention |∂h_T / ∂h_t| Over Sequence Distance',
    equation: 'cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ c̃ₜ   (Additive Constant Error Carousel)',
    controls: [
      { key: 'arch', label: 'Recurrent Architecture', type: 'select', default: 'lstm', options: [
        { value: 'rnn', label: 'Vanilla RNN: hₜ = tanh(W hₜ₋₁ + U xₜ)' },
        { value: 'lstm', label: 'LSTM: Gated Additive Cell Highway cₜ' },
      ]},
      { key: 'forget', label: 'LSTM Forget Gate fₜ (Retention)', min: 0.45, max: 0.99, step: 0.01, default: 0.94, unit: '' },
      { key: 'seqLen', label: 'Sequence Distance T', min: 10, max: 60, step: 2, default: 36, unit: 'tokens' },
    ],
    insight: {
      bottleneck: 'Vanilla RNNs repeatedly multiply the hidden state by W_hh at every token—causing gradients to decay exponentially (~0.7ᵀ → 0) so the model forgets the subject of a paragraph by the time it reaches the verb!',
      breakthrough: 'Hochreiter & Schmidhuber’s LSTM (1997) added an ADDITIVE Cell-State conveyor belt cₜ = fₜ⊙cₜ₋₁ + iₜ⊙c̃ₜ controlled by learned Forget/Input/Output gates. Yet RNNs/LSTMs STILL suffer a fatal GPU flaw: step t CANNOT run until step t−1 finishes—setting the stage for Transformers!',
      formula: 'RNN Path Length = O(T) sequential  ⇒  Cannot parallelize across sequence!',
    },
    models: [
      { name: 'LSTM (Hochreiter & Schmidhuber)', year: '1997', impact: 'Solved vanishing gradients in sequences; powered Google Translate & speech for a decade.' },
      { name: 'GRU (Cho et al.)', year: '2014', impact: 'Streamlined 2-gate recurrence matching LSTM with fewer parameters.' },
      { name: 'Seq2Seq + Bahdanau Attention', year: '2014–15', impact: 'First neural machine translation + additive attention bridge that led directly to Transformers!' },
    ],
    init: () => ({ t: 0 }),
    step: (st, p, dt) => { st.t += dt; },
    render: (sim, gr, st, p) => {
      const { ctx, w, h } = sim;
      AILab.clearGrid(ctx, w, h, 36);
      const tokens = ['The', 'cat', 'that', 'chased', 'mice', 'was'];
      const n = tokens.length;
      const activeIdx = Math.floor(st.t * 1.4) % n;
      const bw = Math.min(72, (w - 80) / n - 14);
      const yCell = h * 0.56;
      const yHighway = h * 0.27;

      // Top Additive Cell-State Highway (LSTM)
      if (p.arch === 'lstm') {
        ctx.save();
        ctx.strokeStyle = C.gold; ctx.lineWidth = 3.2;
        ctx.shadowColor = C.gold; ctx.shadowBlur = 10;
        ctx.beginPath(); ctx.moveTo(28, yHighway); ctx.lineTo(w - 28, yHighway); ctx.stroke();
        ctx.fillStyle = C.gold; ctx.font = '600 11px "JetBrains Mono", monospace';
        ctx.fillText(`LSTM Additive Cell-State Highway cₜ (fₜ = ${p.forget.toFixed(2)}) →`, 32, yHighway - 12);
        ctx.restore();
      } else {
        ctx.fillStyle = C.coral; ctx.font = '600 11px "JetBrains Mono", monospace';
        ctx.fillText('Vanilla RNN: Multiplicative tanh(W hₜ₋₁) — Memory Fades Exponentially!', 32, yHighway - 4);
      }

      tokens.forEach((tok, i) => {
        const cx = 56 + (i / (n - 1)) * (w - 112);
        const age = Math.max(0, activeIdx - i);
        const mem = p.arch === 'lstm' ? Math.pow(p.forget, age) : Math.pow(0.58, age);
        const isCur = i === activeIdx;
        const borderCol = isCur ? C.gold : (p.arch === 'lstm' ? C.cyan : C.coral);

        AILab.drawRoundRect(ctx, cx - bw / 2, yCell - 24, bw, 48, 9,
          `rgba(16, 24, 43, ${0.65 + 0.3 * mem})`, borderCol, isCur ? 2.5 : 1.5);
        ctx.fillStyle = C.white; ctx.font = '600 11px "JetBrains Mono", monospace'; ctx.textAlign = 'center';
        ctx.fillText(p.arch === 'lstm' ? `LSTM` : `RNN`, cx, yCell - 4);
        ctx.fillStyle = C.muted; ctx.font = '10px "JetBrains Mono", monospace';
        ctx.fillText(`h_${i + 1}`, cx, yCell + 12);

        // Input token below
        ctx.fillStyle = isCur ? C.gold : C.cyan;
        ctx.font = '600 12px "Inter", sans-serif';
        ctx.fillText(`"${tok}"`, cx, yCell + 68);
        AILab.drawVector(ctx, cx, yCell + 52, cx, yCell + 26, 'rgba(88,196,221,0.65)', '', 1.6);

        // Highway tap for LSTM
        if (p.arch === 'lstm') {
          AILab.drawVector(ctx, cx, yCell - 26, cx, yHighway + 6, 'rgba(240,196,25,0.65)', '', 1.6);
          AILab.drawGlowDot(ctx, cx, yHighway, 5.5, C.gold, '#fff');
        }
        // Horizontal sequential arrow to next step
        if (i < n - 1) {
          const nx = 56 + ((i + 1) / (n - 1)) * (w - 112);
          AILab.drawVector(ctx, cx + bw / 2 + 2, yCell, nx - bw / 2 - 2, yCell,
            i < activeIdx ? C.cyan : 'rgba(148,163,184,0.35)', '', 2.0);
        }
      });
      ctx.textAlign = 'left';
      ctx.fillStyle = C.muted; ctx.font = '11px "JetBrains Mono", monospace';
      ctx.fillText('⚠ Sequential Constraint: Step t MUST wait for Step t−1 (No GPU Sequence Parallelism)', 18, h - 12);

      // Graph: Long-range gradient retention vs sequence distance
      const ptsRnn = [], ptsLstm = [], ptsAttn = [];
      for (let d = 0; d <= p.seqLen; d++) {
        ptsRnn.push([d, Math.pow(0.72, d)]);
        ptsLstm.push([d, Math.pow(p.forget, d)]);
        ptsAttn.push([d, 1.0]); // O(1) direct attention hop!
      }
      AILab.drawPlot(gr.ctx, gr.w, gr.h, {
        xMin: 0, xMax: p.seqLen, yMin: 0, yMax: 1.12,
        xLabel: 'Token Distance Δt', yLabel: 'Signal / Gradient Retention',
        series: [
          { pts: ptsRnn, color: C.coral, width: p.arch === 'rnn' ? 3.0 : 1.7, label: 'Vanilla RNN' },
          { pts: ptsLstm, color: C.gold, width: p.arch === 'lstm' ? 3.0 : 1.7, label: `LSTM (f=${p.forget})` },
          { pts: ptsAttn, color: C.cyan, width: 2.0, dashed: true, label: 'Attention O(1)' },
        ],
      });

      const endRnn = Math.pow(0.72, p.seqLen);
      const endLstm = Math.pow(p.forget, p.seqLen);
      return {
        readout: `Token "${tokens[activeIdx]}" (t=${activeIdx + 1}) · Sequential O(T)`,
        metrics: [
          { k: `RNN @ Δt=${p.seqLen}`, v: endRnn.toExponential(1) },
          { k: `LSTM @ Δt=${p.seqLen}`, v: `${(endLstm * 100).toFixed(1)}%` },
          { k: 'Path Length', v: 'O(T) Sequential' },
          { k: 'GPU Parallelism', v: 'BLOCKED (Next → Attention!)' },
        ],
      };
    },
  });
})();
