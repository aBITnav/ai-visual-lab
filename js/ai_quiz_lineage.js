/*
 * Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
 * Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
 * SPDX-License-Identifier: LicenseRef-EASL-1.0
 * https://eabhisoft.github.io/eAbhiSoft/license.html
 */

/* ==========================================================================
   AI Visual Lab — Architectural Evolution Lineage + 24 Conceptual Quiz Bank
   ========================================================================== */
window.AILab = window.AILab || {};

AILab.lineage = [
  {
    year: '1958–1986', era: 'Gen I · Foundations', title: 'Regression → Backprop MLP',
    bottleneck: 'Linear models fail on XOR; multi-layer weights had no scalable training algorithm.',
    unlock: 'Chain-rule reverse-mode autodiff (Backprop) + differentiable losses.',
    models: 'Perceptron, Logistic Regression, Multi-Layer Perceptron',
    jump: 'ai-02',
  },
  {
    year: '1989–2015', era: 'Gen I · Vision', title: 'CNN Weight Sharing → ResNet Skip Highways',
    bottleneck: 'Dense layers explode on pixels (150M+ weights); deep Sigmoid nets suffer vanishing gradients.',
    unlock: 'Sliding shared 3×3 convolutions (LeNet/AlexNet) + Residual skip connections y = x + F(x) (ResNet).',
    models: 'LeNet-5, AlexNet, VGG, ResNet-152, ConvNeXt, YOLO',
    jump: 'ai-03',
  },
  {
    year: '1997–2015', era: 'Gen I · Sequences', title: 'RNN → LSTM Additive Cell Highway',
    bottleneck: 'Vanilla RNNs multiply hidden states repeatedly, erasing memory after ~10 tokens.',
    unlock: 'Gated additive cell-state conveyor belt cₜ + Bahdanau attention bridge.',
    models: 'LSTM, GRU, Seq2Seq NMT',
    jump: 'ai-04',
  },
  {
    year: '2017', era: 'Gen II · Landmark', title: 'Attention Is All You Need (Transformer)',
    bottleneck: 'RNNs/LSTMs are strictly sequential O(T), blocking GPU parallel training across sequence length.',
    unlock: 'Scaled Dot-Product Self-Attention softmax(QKᵀ/√dₖ)V routes all tokens in O(1) parallel depth!',
    models: 'Original Transformer, BERT, GPT-1/2/3/4, T5, ViT, AlphaFold 2',
    jump: 'ai-05',
  },
  {
    year: '2021–2023', era: 'Gen II · Context & Scale', title: 'RoPE + Chinchilla Scaling + GQA',
    bottleneck: 'Absolute positional encodings break on long contexts; raw MHA KV-Cache overflows VRAM.',
    unlock: 'Rotary complex-plane embeddings (RoPE) + Chinchilla optimal N:D scaling + Grouped-Query Attention.',
    models: 'LLaMA 1/2/3, Mistral, Gemma, PaLM, Chinchilla',
    jump: 'ai-06',
  },
  {
    year: '2022–2024', era: 'Gen III · Hardware-Aware', title: 'FlashAttention & IO-Aware Tiling',
    bottleneck: 'Standard attention hits the HBM memory wall materializing giant N×N score matrices.',
    unlock: 'Tiled on-chip SRAM online softmax—100% exact math, O(N) memory, 2–4× faster wall clock!',
    models: 'FlashAttention-1/2/3, Ring Attention, PyTorch SDPA (universal)',
    jump: 'ai-08',
  },
  {
    year: '2021–2026', era: 'Gen III · Sparse & Linear', title: 'Sparse MoE, DeepSeek MLA & Mamba SSM',
    bottleneck: 'Dense 600B+ models cost too many FLOPs/token; quadratic attention limits million-token streams.',
    unlock: 'Top-K conditional expert routing (MoE), low-rank KV compression (MLA), & input-selective O(N) SSMs (Mamba).',
    models: 'Mixtral, Gemini 1.5/2.5, DeepSeek-V3 (671B/37B), Mamba-2, Jamba',
    jump: 'ai-09',
  },
  {
    year: '2020–2026', era: 'Gen IV · Media', title: 'Diffusion → DiT & Rectified Flow Matching',
    bottleneck: 'GANs collapse modes; classic DDPM takes 1,000 curved stochastic steps.',
    unlock: 'Diffusion Transformers (DiT) + straight Rectified Flow velocity fields generating photorealistic video in 10–25 steps!',
    models: 'Stable Diffusion 3, FLUX.1, Sora, Veo, Imagen 3, AlphaFold 3',
    jump: 'ai-12',
  },
  {
    year: '2022–2026', era: 'Gen IV · Reasoning Frontier', title: 'RLHF → DPO → GRPO & Test-Time Compute',
    bottleneck: 'Pre-training alone hits internet-text ceilings and struggles with multi-step formal verification.',
    unlock: 'Critic-free Group Relative RL (GRPO) on verifiable rewards + Test-Time Thinking Search (System 2 AI)!',
    models: 'OpenAI o1/o3, DeepSeek-R1, Gemini 2.5 Pro Thinking, Claude 3.7/4',
    jump: 'ai-14',
  },
];

AILab.quizzes = [
  {
    id: 'aq-01', tag: 'Attention Core', jump: 'ai-05',
    q: 'In "Attention Is All You Need", WHY do we divide the dot product Q·Kᵀ by √dₖ before applying Softmax?',
    options: [
      'To reduce matrix multiplication FLOPs by √dₖ',
      'Because Var(q·k) grows linearly with dₖ; without dividing by √dₖ, large logits saturate Softmax into 1-hot peaks with near-zero gradients!',
      'To enforce causal masking of future tokens',
      'Because Query and Key vectors have different lengths',
    ],
    ans: 1,
    explain: 'If components of q, k have mean 0 and variance 1, their dot product has variance dₖ (std = √dₖ). Dividing by √dₖ restores unit variance so Softmax stays in its smooth, high-gradient regime!',
  },
  {
    id: 'aq-02', tag: 'Attention Core', jump: 'ai-05',
    q: 'What is the fundamental GPU advantage of Self-Attention over LSTM/RNN during training?',
    options: [
      'Self-Attention uses strictly fewer FLOPs on million-token sequences',
      'Self-Attention connects any two tokens in O(1) path length and processes ALL sequence positions in parallel matrix multiplies!',
      'Self-Attention requires zero positional information',
      'Self-Attention eliminates the need for residual skip connections',
    ],
    ans: 1,
    explain: 'RNNs/LSTMs must wait sequentially for hₜ₋₁ before computing hₜ (O(T) sequential depth). Transformers compute all positions simultaneously in one GEMM and link distant tokens in a single O(1) hop!',
  },
  {
    id: 'aq-03', tag: 'Foundations', jump: 'ai-02',
    q: 'Why did Residual Skip Connections (y = x + F(x) in ResNet) allow neural networks to scale from ~20 layers to 1,000+ layers?',
    options: [
      'They replace matrix multiplies with convolutions',
      'The derivative ∂y/∂x = I + ∂F/∂x creates an unimpeded additive gradient highway directly back to early layers',
      'They eliminate all non-convex local minima',
      'They double the number of trainable weights',
    ],
    ans: 1,
    explain: 'In a residual block, backpropagating through the identity branch passes gradients straight through multiplied by 1—preventing multiplicative vanishing gradients. Every Transformer sublayer uses this exact trick!',
  },
  {
    id: 'aq-04', tag: 'Foundations', jump: 'ai-03',
    q: 'Why does a 3×3 Convolutional layer need orders of magnitude fewer parameters than a Dense MLP layer on high-resolution images?',
    options: [
      'Convolutions discard color channels',
      'Spatial weight sharing reuses the same tiny K×K kernel across every pixel, making parameter count K²·C_in·C_out independent of image H×W!',
      'CNNs never use activation functions',
      'Convolutions only connect to the center pixel',
    ],
    ans: 1,
    explain: 'A 3×3 CNN with 64 filters has only 3×3×3×64 = 1,728 weights whether the image is 32×32 or 4K—exploiting translation equivariance!',
  },
  {
    id: 'aq-05', tag: 'Systems & Efficiency', jump: 'ai-08',
    q: 'Is FlashAttention an approximation (like sparse/linear attention) or mathematically EXACT?',
    options: [
      'An approximation that drops the smallest 50% of attention weights',
      '100% mathematically EXACT — it fuses tiled QKᵀ → online softmax → V inside fast on-chip SRAM to avoid slow HBM round-trips!',
      'Exact only for causal decoders, approximate for encoders',
      'It reduces total FLOPs from O(N²) to O(N)',
    ],
    ans: 1,
    explain: 'FlashAttention actually performs slightly MORE FLOPs (recomputing during backprop), yet runs 2–4× faster and uses O(N) memory because modern GPUs are bottlenecked by HBM memory bandwidth, not FLOPs!',
  },
  {
    id: 'aq-06', tag: 'Modern Frontier', jump: 'ai-06',
    q: 'What makes RoPE (Rotary Position Embeddings) geometrically special compared to adding sinusoidal vectors to embeddings?',
    options: [
      'It removes the need for Softmax',
      'Rotating Qₘ and Kₙ in 2D complex planes makes their dot product (Rₘq)ᵀ(Rₙk) = qᵀR_{n−m}k depend STRICTLY on relative distance (m − n) while preserving norms!',
      'It cuts attention complexity from O(N²) to O(N)',
      'It eliminates KV-Cache memory completely',
    ],
    ans: 1,
    explain: 'Orthogonal rotation matrices satisfy RₘᵀRₙ = R_{n−m}, cleanly injecting pure relative position into attention scores and enabling smooth long-context extension via base frequency scaling!',
  },
  {
    id: 'aq-07', tag: 'Modern Frontier', jump: 'ai-09',
    q: 'In a Sparse Mixture of Experts (MoE) model like DeepSeek-V3 (671B total / 37B active), what failure mode occurs if you train without load balancing?',
    options: [
      'Weights explode to infinity',
      'Router Collapse — the gating network sends almost all tokens to the same 1–2 experts while leaving the other experts untrained and idle!',
      'Attention heads become strictly causal',
      'The context window shrinks to 512 tokens',
    ],
    ans: 1,
    explain: 'A rich-get-richer feedback loop causes early-improving experts to grab all tokens unless an auxiliary load-balancing loss (or dynamic bias term as in DeepSeek-V3) spreads utilization evenly!',
  },
  {
    id: 'aq-08', tag: 'Systems & Efficiency', jump: 'ai-07',
    q: 'During long-context autoregressive generation (1 token at a time), what is the PRIMARY hardware bottleneck of a 70B Dense Transformer?',
    options: [
      'CPU tokenization speed',
      'GPU HBM Memory Bandwidth — streaming all model weights + massive KV-Cache from HBM for every single generated token!',
      'Floating-point Tensor Core peak TFLOPS',
      'Disk SSD read speed',
    ],
    ans: 1,
    explain: 'Single-batch decode has tiny arithmetic intensity: reading 140 GB of weights + tens of GB of KV-Cache per token leaves Tensor Cores starved—which is why GQA, DeepSeek MLA, and FP8 quantization are huge speedups!',
  },
  {
    id: 'aq-09', tag: 'Modern Frontier', jump: 'ai-10',
    q: 'What key insight turned classic linear State Space Models (S4) into Mamba, allowing it to rival Transformers on language?',
    options: [
      'Adding a 128K KV-Cache',
      'Making the discretization step Δ(xₜ) and matrices B(xₜ), C(xₜ) INPUT-SELECTIVE so the model dynamically decides what to store or ignore in its O(1) state!',
      'Removing all nonlinear activations',
      'Training exclusively with genetic algorithms',
    ],
    ans: 1,
    explain: 'Time-invariant linear SSMs couldn’t selectively copy or filter content-dependent tokens. Input-dependent gating Δ(xₜ) gives Mamba content-aware memory with O(N) scan training and O(1) decode state!',
  },
  {
    id: 'aq-10', tag: 'Systems & Efficiency', jump: 'ai-11',
    q: 'In LoRA fine-tuning (W = W₀ + BA), why is matrix B initialized to ALL ZEROS while A uses random Gaussian values?',
    options: [
      'To reduce VRAM by another 50%',
      'So that at step 0, ΔW = BA = 0 identically—preserving the pretrained model’s exact behavior at initialization while keeping gradients nonzero through A!',
      'Because zero matrices are faster to multiply on Tensor Cores',
      'To force the adapter rank to stay equal to 1',
    ],
    ans: 1,
    explain: 'Initializing B = 0 ensures the fine-tuned model starts identically to the strong pretrained base W₀ without random noise shock, while nonzero A lets ∂L/∂B flow immediately on step 1!',
  },
  {
    id: 'aq-11', tag: 'Modern Frontier', jump: 'ai-12',
    q: 'Why can Rectified Flow Matching (Stable Diffusion 3 / FLUX) generate crisp images in 10–25 steps whereas classic DDPM often needed 500–1,000?',
    options: [
      'Flow Matching skips using neural networks',
      'It trains the velocity field along STRAIGHT linear paths between Gaussian noise and data, minimizing trajectory curvature so large ODE steps stay accurate!',
      'It only generates 64×64 thumbnails',
      'It uses adversarial GAN discriminators at every step',
    ],
    ans: 1,
    explain: 'Curved stochastic diffusion trajectories require tiny step sizes to avoid drifting off the manifold. Straightening transport paths into nearly linear ODEs lets Euler/midpoint solvers leap straight to data in ~15 steps!',
  },
  {
    id: 'aq-12', tag: 'Alignment & Reasoning', jump: 'ai-13',
    q: 'How does DeepSeek’s GRPO (Group Relative Policy Optimization) cut RL post-training VRAM nearly in half compared to classic PPO?',
    options: [
      'It trains only the embedding layer',
      'It eliminates the entire separate Value/Critic network by sampling a group of G completions per prompt and normalizing each reward against the group’s own mean & std!',
      'It removes the KL divergence penalty completely',
      'It replaces RL with supervised cross-entropy',
    ],
    ans: 1,
    explain: 'In PPO, the Critic is another full-sized LLM in VRAM. GRPO replaces the learned value baseline with the empirical group mean Aᵢ = (rᵢ − mean(r))/std(r), thriving on verifiable math & coding rewards!',
  },
  {
    id: 'aq-13', tag: 'Alignment & Reasoning', jump: 'ai-14',
    q: 'What is the central discovery of "Test-Time Compute Scaling" (OpenAI o1/o3, DeepSeek-R1, Gemini Thinking)?',
    options: [
      'Larger training datasets are no longer helpful',
      'Accuracy on hard math/coding/science scales smoothly with log(Thinking Tokens) spent on RL-trained self-verification & backtracking at inference time!',
      'Zero-shot System-1 prompting always beats Chain-of-Thought',
      'Quantizing weights to 1-bit doubles reasoning accuracy',
    ],
    ans: 1,
    explain: 'Test-Time Compute opens a second orthogonal scaling axis: trading extra inference tokens for iterative search, hypothesis checking, and error correction lets models solve Olympiad problems impossible in one forward pass!',
  },
  {
    id: 'aq-14', tag: 'Scaling Laws', jump: 'ai-07',
    q: 'Why did Meta train LLaMA-3 8B on 15 TRILLION tokens (~1,875 tokens/param) when Chinchilla-optimal training says ~20 tokens/param (~160B tokens)?',
    options: [
      'Chinchilla scaling laws broke down completely',
      'Chinchilla minimizes TRAINING FLOPs only; over-training a compact 8B model dramatically lowers long-term INFERENCE cost across billions of user queries!',
      'Because 8B models cannot overfit',
      'Because RoPE requires at least 10 trillion tokens',
    ],
    ans: 1,
    explain: 'Training happens once, while inference runs billions of times! Pushing past Chinchilla-optimal into the "inference-optimal over-trained" regime packs 70B-class performance into an ultra-fast 8B serving footprint.',
  },
];
