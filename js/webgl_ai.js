/*
 * Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
 * Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
 * SPDX-License-Identifier: LicenseRef-EASL-1.0
 * https://eabhisoft.github.io/eAbhiSoft/license.html
 */

/* ==========================================================================
   AI Visual Lab — 4 Real-Time GPU WebGL GLSL Shaders for Modern AI Concepts
     1. 3D Non-Convex Neural Loss Landscape & Optimizer Flow (SGD vs AdamW)
     2. Score-Based Diffusion & Rectified Flow Vector Field (Noise -> Manifold)
     3. 3D Semantic Embedding Manifold & Cosine Attention Rays
     4. Deep Neural Nonlinear Feature-Space Warping (Spiral Decision Boundary)
   ========================================================================== */
(() => {
  const VERT_SRC = `
    attribute vec2 a_pos;
    varying vec2 v_uv;
    void main() {
      v_uv = a_pos * 0.5 + 0.5;
      gl_Position = vec4(a_pos, 0.0, 1.0);
    }
  `;

  const SHADERS = [
    {
      id: 'gl-loss',
      title: 'Non-Convex Loss Landscape & AdamW vs. SGD',
      badge: 'WebGL GPU · Optimization Geometry',
      equation: 'θ_{t+1} = θ_t − η · m̂_t / (√v̂_t + ε) − ηλθ_t',
      description: 'Real-time GPU contour topography of a rugged non-convex neural loss landscape with narrow ravines, saddle points, and sharp vs. flat minima. Watch adaptive gradient flow navigate curvature where naive SGD oscillates!',
      insight: 'Key Insight: Deep nets suffer from extreme curvature anisotropy (steep walls, flat valleys) and exponentially many saddle points. AdamW normalizes per-parameter step sizes by running gradient variance √v̂_t and decouples weight decay—enabling stable training of 100B+ parameter Transformers.',
      models: 'GPT-3/4, LLaMA-3, Gemini, Claude, ViT, DeepSeek-V3 (AdamW / Muon)',
      controls: [
        { key: 'p1', label: 'Anisotropy / Ravine Curvature', min: 0.4, max: 2.6, step: 0.05, default: 1.4, unit: 'κ' },
        { key: 'p2', label: 'Non-Convex Roughness', min: 0.0, max: 1.8, step: 0.05, default: 0.75, unit: '' },
        { key: 'p3', label: 'Learning Rate Flow Speed', min: 0.2, max: 2.5, step: 0.05, default: 1.1, unit: 'η' },
      ],
      frag: `
        precision highp float;
        varying vec2 v_uv;
        uniform vec2 u_res;
        uniform float u_time;
        uniform vec2 u_mouse;
        uniform float u_p1;
        uniform float u_p2;
        uniform float u_p3;

        float lossFn(vec2 p) {
          // Rosenbrock-inspired ravine + multi-basin non-convex landscape
          float flatMin = exp(-dot(p - vec2(0.75, 0.25), p - vec2(0.75, 0.25)) * 1.4);
          float sharpMin = exp(-dot(p - vec2(-0.85, -0.45), p - vec2(-0.85, -0.45)) * 6.5);
          float ravine = 0.22 * (p.x * p.x + u_p1 * 2.2 * pow(p.y - 0.35 * sin(p.x * 2.0), 2.0));
          float ripples = u_p2 * 0.16 * (sin(p.x * 4.5) * cos(p.y * 4.5) + 0.5 * sin(p.x * 7.0 - p.y * 5.0));
          return ravine + ripples - 0.85 * flatMin - 0.95 * sharpMin + 1.1;
        }

        vec2 gradLoss(vec2 p) {
          float e = 0.01;
          return vec2(lossFn(p + vec2(e, 0.0)) - lossFn(p - vec2(e, 0.0)),
                      lossFn(p + vec2(0.0, e)) - lossFn(p - vec2(0.0, e))) / (2.0 * e);
        }

        void main() {
          vec2 p = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y) * 3.0;
          float L = lossFn(p);
          vec2 g = gradLoss(p);
          float gMag = length(g);
          float ang = atan(g.y, g.x);

          // Manim obsidian + cyan/gold topographic contours
          float iso = smoothstep(0.90, 0.995, abs(cos(L * 18.0)));
          float flow = smoothstep(0.84, 0.99, abs(sin(ang * 7.0 + L * 4.0))) *
                       (0.45 + 0.55 * sin(L * 10.0 + u_time * 3.6 * u_p3));

          vec3 base = mix(vec3(0.03, 0.12, 0.24), vec3(0.32, 0.08, 0.22), clamp(L * 0.42, 0.0, 1.0));
          vec3 col = vec3(0.018, 0.028, 0.058) + base * 0.72;
          col += vec3(0.95, 0.78, 0.24) * iso * 0.55;
          col += vec3(0.35, 0.85, 0.98) * flow * clamp(gMag * 0.35, 0.08, 0.8);

          // Animated AdamW (cyan) vs SGD (coral) particles racing into the flat minimum!
          float cyc = mod(u_time * 0.55 * u_p3, 3.2);
          vec2 adamP = mix(vec2(-1.1, 0.85), vec2(0.75, 0.25), 1.0 - exp(-cyc * 1.45));
          adamP.y += 0.12 * sin(cyc * 3.0) * exp(-cyc * 1.1);
          vec2 sgdP = mix(vec2(-1.1, 0.85), vec2(0.75, 0.25), clamp(cyc * 0.22, 0.0, 0.72));
          sgdP.y += 0.38 * sin(cyc * 10.0) * exp(-cyc * 0.35);

          float dA = length(p - adamP);
          float dS = length(p - sgdP);
          col += vec3(0.35, 0.92, 1.0) * exp(-dA * dA * 180.0) * 1.6;
          col += vec3(1.0, 0.40, 0.35) * exp(-dS * dS * 180.0) * 1.5;

          // Target flat basin beacon
          float dMin = length(p - vec2(0.75, 0.25));
          col += vec3(0.52, 0.95, 0.55) * exp(-dMin * dMin * 40.0) * 0.45;

          gl_FragColor = vec4(col / (1.0 + col * 0.35), 1.0);
        }
      `,
    },
    {
      id: 'gl-diffusion',
      title: 'Diffusion Score Field & Rectified Flow Matching',
      badge: 'WebGL GPU · Generative Flow',
      equation: 'dx = [f(x,t) − g(t)² ∇ₓ log pₜ(x)] dt',
      description: 'Per-pixel GPU score function ∇ₓ log pₜ(x) guiding random Gaussian noise smoothly onto a structured multi-modal data manifold. Watch how raising the noise schedule σ(t) blurs separate modes into a single isotropic cloud, then reverses cleanly back into crisp modes!',
      insight: 'Key Insight: Directly mapping noise → pixels in one forward pass fails on complex distributions. Diffusion learns the local gradient (score) pointing back toward the data manifold at every noise scale; Flow Matching straightens these paths into nearly linear ODE trajectories for 4–20 step generation!',
      models: 'DDPM, Stable Diffusion 3, FLUX.1, Sora, Veo, Imagen 3, AlphaFold 3',
      controls: [
        { key: 'p1', label: 'Diffusion Time t (0=Data, 1=Noise)', min: 0.05, max: 1.0, step: 0.02, default: 0.32, unit: 't' },
        { key: 'p2', label: 'Manifold Mode Separation', min: 0.4, max: 1.4, step: 0.05, default: 0.9, unit: '' },
        { key: 'p3', label: 'Flow Advection Speed', min: 0.2, max: 2.5, step: 0.05, default: 1.2, unit: '×' },
      ],
      frag: `
        precision highp float;
        varying vec2 v_uv;
        uniform vec2 u_res;
        uniform float u_time;
        uniform float u_p1;
        uniform float u_p2;
        uniform float u_p3;

        void main() {
          vec2 p = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y) * 2.8;
          // Oscillate gently around user's t or hold interactive
          float sigma = 0.14 + u_p1 * 0.72;
          float invVar = 1.0 / (2.0 * sigma * sigma);

          // 4-mode target data manifold (Gaussian Mixture)
          float a = u_p2;
          vec2 m0 = vec2( a,  0.55 * a);
          vec2 m1 = vec2(-a,  0.55 * a);
          vec2 m2 = vec2( 0.0, -0.82 * a);
          vec2 m3 = vec2( 0.0,  0.15 * a);

          float w0 = exp(-dot(p - m0, p - m0) * invVar);
          float w1 = exp(-dot(p - m1, p - m1) * invVar);
          float w2 = exp(-dot(p - m2, p - m2) * invVar);
          float w3 = exp(-dot(p - m3, p - m3) * invVar) * 0.75;
          float density = w0 + w1 + w2 + w3 + 1e-4;

          // Exact score vector grad_x log p_t(x)
          vec2 score = (-(p - m0) * w0 - (p - m1) * w1 - (p - m2) * w2 - (p - m3) * w3) / (density * sigma * sigma);
          float sMag = length(score);
          float ang = atan(score.y, score.x);

          // Flowing score field streamlines pulling inward toward data modes
          float logP = log(density);
          float contours = smoothstep(0.88, 0.995, abs(cos(logP * 4.5)));
          float pulses = smoothstep(0.84, 0.99, abs(sin(ang * 8.0 + logP * 1.5))) *
                         (0.45 + 0.55 * sin(logP * 3.5 - u_time * 3.5 * u_p3));

          vec3 col = vec3(0.018, 0.028, 0.058);
          col += mix(vec3(0.14, 0.16, 0.45), vec3(0.28, 0.82, 0.98), clamp(density * 0.75, 0.0, 1.0)) * 0.65;
          col += vec3(0.96, 0.78, 0.25) * pow(clamp(density, 0.0, 1.2), 2.2) * 0.55;
          col += vec3(0.75, 0.55, 0.98) * contours * 0.32;
          col += vec3(0.42, 0.92, 0.98) * pulses * clamp(sMag * 0.22, 0.08, 0.85);

          gl_FragColor = vec4(col / (1.0 + col * 0.35), 1.0);
        }
      `,
    },
    {
      id: 'gl-latent',
      title: '3D Semantic Embedding Manifold & Attention Field',
      badge: 'WebGL Raymarch · Vector Space Geometry',
      equation: 'Attn(Q, K, V) = softmax(Q Kᵀ / √dₖ) V',
      description: 'Volumetric 3D GPU visualization of semantic concept clusters inside a Transformer’s latent embedding hypersphere—where linear vector arithmetic (King − Man + Woman ≈ Queen) and multi-head cosine-similarity attention bridges emerge naturally.',
      insight: 'Key Insight: Representing discrete symbols as dense continuous vectors allows neural networks to exploit geometric superposition—storing far more concepts as nearly orthogonal directions in high-dimensional space than there are axes!',
      models: 'Word2Vec, CLIP, BERT, GPT-4, Gemini Multimodal Embeddings, SAE Mechanistic Interpretability',
      controls: [
        { key: 'p1', label: 'Cluster Tightness (1/Temperature)', min: 0.5, max: 2.5, step: 0.05, default: 1.35, unit: '1/τ' },
        { key: 'p2', label: 'Orbit Spin Speed', min: 0.0, max: 2.5, step: 0.1, default: 0.9, unit: 'ω' },
        { key: 'p3', label: 'Attention Bridge Glow', min: 0.2, max: 2.0, step: 0.05, default: 1.2, unit: '×' },
      ],
      frag: `
        precision highp float;
        varying vec2 v_uv;
        uniform vec2 u_res;
        uniform float u_time;
        uniform vec2 u_cam;
        uniform float u_zoom;
        uniform float u_p1;
        uniform float u_p2;
        uniform float u_p3;

        void main() {
          vec2 uv = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y);
          float yaw = u_cam.x + u_time * 0.22 * u_p2;
          float pitch = clamp(u_cam.y, -1.2, 1.2);
          float dist = 6.2 / max(0.5, u_zoom);

          vec3 ro = vec3(dist * cos(pitch) * sin(yaw), dist * sin(pitch), dist * cos(pitch) * cos(yaw));
          vec3 fwd = normalize(-ro);
          vec3 right = normalize(cross(fwd, vec3(0.0, 1.0, 0.0)));
          vec3 up = cross(right, fwd);
          vec3 rd = normalize(fwd * 1.48 + right * uv.x + up * uv.y);

          // 5 semantic cluster centroids on latent hypersphere
          vec3 c0 = vec3( 1.25,  0.55,  0.40);
          vec3 c1 = vec3(-1.15,  0.65, -0.35);
          vec3 c2 = vec3( 0.20, -1.15,  0.75);
          vec3 c3 = vec3(-0.35, -0.30, -1.35);
          vec3 c4 = vec3( 0.05,  1.25, -0.20);

          vec3 col = vec3(0.016, 0.026, 0.055) * (1.15 - 0.5 * length(uv));
          vec3 accum = vec3(0.0);
          float t = max(0.2, dist - 4.2);
          float tMax = dist + 4.2;

          for (int i = 0; i < 56; i++) {
            vec3 p = ro + rd * t;
            float r = length(p);
            if (r < 3.6) {
              float d0 = exp(-dot(p - c0, p - c0) * 1.9 * u_p1);
              float d1 = exp(-dot(p - c1, p - c1) * 1.9 * u_p1);
              float d2 = exp(-dot(p - c2, p - c2) * 1.9 * u_p1);
              float d3 = exp(-dot(p - c3, p - c3) * 1.9 * u_p1);
              float d4 = exp(-dot(p - c4, p - c4) * 1.9 * u_p1);

              // Unit hypersphere shell halo (RMSNorm / L2-normalized embeddings!)
              float shell = exp(-pow((r - 1.48) * 7.0, 2.0)) * 0.14;
              // Attention wave connecting clusters
              float bridge = (d0 * d1 + d1 * d4 + d0 * d2 + d2 * d3) * 14.0 * u_p3 * (0.65 + 0.35 * sin(r * 6.0 - u_time * 3.0));

              accum += (vec3(0.28, 0.82, 0.98) * d0
                      + vec3(0.98, 0.78, 0.22) * d1
                      + vec3(0.98, 0.40, 0.36) * d2
                      + vec3(0.52, 0.88, 0.46) * d3
                      + vec3(0.72, 0.48, 0.98) * d4
                      + vec3(0.55, 0.85, 1.0) * (shell + bridge)) * 0.08;
            }
            t += 0.15;
            if (t > tMax) break;
          }

          col += accum;
          gl_FragColor = vec4(col / (1.0 + col * 0.48), 1.0);
        }
      `,
    },
    {
      id: 'gl-manifold',
      title: 'Deep Neural Feature Warping (Nonlinear Decision Boundary)',
      badge: 'WebGL GPU · Representation Learning',
      equation: 'h⁽ˡ⁾ = σ(W⁽ˡ⁾ h⁽ˡ⁻¹⁾ + b⁽ˡ⁾)',
      description: 'Watch how a multi-layer neural network bends, twists, and unrolls tangled spiral input space so that a single flat linear hyperplane can cleanly separate previously inseparable classes!',
      insight: 'Key Insight: A deep network does NOT draw complicated curves directly—instead, each hidden layer geometrically warps the coordinate grid itself until the final classification layer is just a simple straight line (Logistic Regression on learned features!).',
      models: 'MLPs, ResNets (Neural ODE diffeomorphisms), Normalizing Flows, Vision Transformers',
      controls: [
        { key: 'p1', label: 'Network Depth / Warp Strength', min: 0.0, max: 2.4, step: 0.05, default: 1.35, unit: 'L' },
        { key: 'p2', label: 'Spiral Twist Frequency', min: 0.6, max: 3.2, step: 0.05, default: 1.8, unit: 'ω' },
        { key: 'p3', label: 'Activation Sharpness', min: 0.5, max: 3.5, step: 0.1, default: 1.8, unit: 'β' },
      ],
      frag: `
        precision highp float;
        varying vec2 v_uv;
        uniform vec2 u_res;
        uniform float u_time;
        uniform float u_p1;
        uniform float u_p2;
        uniform float u_p3;

        void main() {
          vec2 p = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y) * 2.5;
          // Apply animated multi-layer nonlinear coordinate warp (ResNet-like residual blocks)
          vec2 z = p;
          float pulse = 0.5 + 0.5 * sin(u_time * 0.9);
          float warp = u_p1 * (0.45 + 0.55 * pulse);
          for (int i = 0; i < 4; i++) {
            float r = length(z);
            float ang = warp * 0.52 * exp(-r * 0.32) * u_p2;
            float ca = cos(ang), sa = sin(ang);
            z = mat2(ca, -sa, sa, ca) * z;
            z += 0.14 * warp * vec2(sin(z.y * 2.2), cos(z.x * 2.2));
          }

          // Final linear classifier hyperplane z.y = 0 in warped space!
          float logit = z.y * u_p3 * 2.4;
          float prob = 1.0 / (1.0 + exp(-logit));
          float boundary = exp(-logit * logit * 2.5);

          // Warped coordinate grid lines showing space deformation
          vec2 g = abs(fract(z * 2.0 - 0.5) - 0.5);
          float gridLine = smoothstep(0.055, 0.01, min(g.x, g.y));

          vec3 classA = vec3(0.10, 0.42, 0.62);
          vec3 classB = vec3(0.58, 0.16, 0.24);
          vec3 col = mix(classA, classB, prob) * 0.72 + vec3(0.02, 0.03, 0.06);
          col += vec3(0.65, 0.85, 1.0) * gridLine * 0.24;
          col += vec3(1.0, 0.88, 0.32) * boundary * 1.15;

          gl_FragColor = vec4(col / (1.0 + col * 0.35), 1.0);
        }
      `,
    },
  ];

  const glCache = new WeakMap();

  function compileShader(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      console.error('AI GLSL compile error:', gl.getShaderInfoLog(sh));
      gl.deleteShader(sh);
      return null;
    }
    return sh;
  }

  function ensureGL(canvas) {
    let state = glCache.get(canvas);
    if (state) return state;
    const gl = canvas.getContext('webgl', { antialias: true }) || canvas.getContext('experimental-webgl');
    if (!gl) return null;
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, -1,1, 1,-1, 1,1]), gl.STATIC_DRAW);
    state = { gl, buf, programs: {} };
    glCache.set(canvas, state);
    return state;
  }

  function getProgram(state, def) {
    if (state.programs[def.id]) return state.programs[def.id];
    const { gl } = state;
    const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, def.frag);
    if (!vs || !fs) return null;
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      console.error('AI GLSL link error:', gl.getProgramInfoLog(prog));
      return null;
    }
    state.programs[def.id] = {
      prog,
      locs: {
        a_pos: gl.getAttribLocation(prog, 'a_pos'),
        u_res: gl.getUniformLocation(prog, 'u_res'),
        u_time: gl.getUniformLocation(prog, 'u_time'),
        u_cam: gl.getUniformLocation(prog, 'u_cam'),
        u_zoom: gl.getUniformLocation(prog, 'u_zoom'),
        u_mouse: gl.getUniformLocation(prog, 'u_mouse'),
        u_p1: gl.getUniformLocation(prog, 'u_p1'),
        u_p2: gl.getUniformLocation(prog, 'u_p2'),
        u_p3: gl.getUniformLocation(prog, 'u_p3'),
      },
    };
    return state.programs[def.id];
  }

  window.AILab = window.AILab || {};
  AILab.shaders = SHADERS;
  AILab.renderWebGL = function (canvas, def, t, params, mouseNorm) {
    const state = ensureGL(canvas);
    if (!state) return false;
    const { gl, buf } = state;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(300, Math.floor(rect.width * dpr));
    const h = Math.max(240, Math.floor(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    gl.viewport(0, 0, w, h);

    const entry = getProgram(state, def);
    if (!entry) return false;
    const { prog, locs } = entry;
    gl.useProgram(prog);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.enableVertexAttribArray(locs.a_pos);
    gl.vertexAttribPointer(locs.a_pos, 2, gl.FLOAT, false, 0, 0);

    if (locs.u_res) gl.uniform2f(locs.u_res, w, h);
    if (locs.u_time) gl.uniform1f(locs.u_time, t);
    if (locs.u_cam) gl.uniform2f(locs.u_cam, AILab.cam.yaw, AILab.cam.pitch);
    if (locs.u_zoom) gl.uniform1f(locs.u_zoom, AILab.cam.zoom || 1.0);
    if (locs.u_mouse) gl.uniform2f(locs.u_mouse, mouseNorm.x, mouseNorm.y);
    if (locs.u_p1) gl.uniform1f(locs.u_p1, parseFloat(params.p1 ?? 1));
    if (locs.u_p2) gl.uniform1f(locs.u_p2, parseFloat(params.p2 ?? 1));
    if (locs.u_p3) gl.uniform1f(locs.u_p3, parseFloat(params.p3 ?? 1));

    gl.drawArrays(gl.TRIANGLES, 0, 6);
    return true;
  };
})();
