# AI Visual Lab — Interactive Architecture, Shader & Scaling Laboratory

<p align="center">
  <a href="https://eabhisoft.github.io/ai-visual-lab/">
    <img src="https://img.shields.io/badge/Launch%20Live%20AI%20Lab-GitHub%20Pages-58c4dd?style=for-the-badge&logo=githubpages&logoColor=050810" alt="Launch Live AI Visual Lab" />
  </a>
  <img src="https://img.shields.io/badge/Generations-14%20Interactive%20Architectures-f0c419?style=for-the-badge" alt="14 Architectures" />
  <img src="https://img.shields.io/badge/WebGL%20Shaders-4%20GPU%20GLSL%20Labs-b388eb?style=for-the-badge" alt="4 WebGL Shaders" />
  <img src="https://img.shields.io/badge/Zero%20Dependencies-Pure%20HTML5%20%2B%20WebGL-83c167?style=for-the-badge" alt="Zero Dependencies" />
</p>

> **Live Interactive Lab:** **[https://eabhisoft.github.io/ai-visual-lab/](https://eabhisoft.github.io/ai-visual-lab/)**
>
> *From Linear Regression, CNNs & LSTMs through **"Attention Is All You Need"** to **RoPE, FlashAttention, Sparse MoE, Mamba SSM, LoRA, Flow Matching Diffusion, GRPO & Test-Time Reasoning AI** — visualized in 3Blue1Brown style with GPU WebGL shaders and multi-generation scaling graphs.*

---

## Five Focused Interactive Modes

1. **🧠 Interactive Era Lab (14 Live Modules — [Launch →](https://eabhisoft.github.io/ai-visual-lab/#ai-05))**
   - Chronological journey across **4 AI Generations**, pairing each live animated architecture with a synchronized analytical graph, **Prior Bottleneck → Key Optimization Insight**, and **Famous Models Built On It**.
2. **✨ GPU WebGL GLSL Shaders (4 Real-Time 60 FPS Labs — [Launch →](https://eabhisoft.github.io/ai-visual-lab/#gl-loss))**
   - **Non-Convex Loss Landscape & AdamW vs. SGD** · **Diffusion Score Field & Rectified Flow** · **3D Semantic Embedding Manifold** · **Deep Neural Feature Warping**.
3. **📈 Multi-Generation AI Scaling Graphs ([Launch →](https://eabhisoft.github.io/ai-visual-lab/#graphs))**
   - Interactive cross-generation analytics: **65 Years of Training Compute (Log FLOPs)** · **Chinchilla Scaling Laws ($L(N,D)$)** · **Context Window Explosion ($64 \to 2\text{M}$ tokens)** · **Intelligence-per-Dollar Pareto Collapse (~100× cost drop)**.
4. **🗺 Architecture Evolution Map ([Launch →](https://eabhisoft.github.io/ai-visual-lab/#lineage))**
   - Visual lineage tracing exactly *which bottleneck* forced each generation's breakthrough, with 1-click jumps to every simulation.
5. **🎯 AI Systems & Architecture Quiz Arena ([Launch →](https://eabhisoft.github.io/ai-visual-lab/#quiz))**
   - 14 sharp conceptual questions testing Attention scaling ($\sqrt{d_k}$), ResNet skip highways, FlashAttention IO exactness, MoE router collapse, LoRA $B=0$ init, Flow Matching, GRPO, and Chinchilla over-training.

---

## Architecture Evolution Lineage (Bottleneck → Key Insight → Famous Models)

```mermaid
flowchart LR
    G1["Gen I: Foundations<br/>Regression → DNN/ResNet<br/>CNN → RNN/LSTM"] --> G2["Gen II: Transformer<br/>Attention Is All You Need<br/>RoPE · KV-Cache (GQA/MLA)"]
    G2 --> G3["Gen III: Hardware & Scale<br/>FlashAttention (SRAM)<br/>Sparse MoE · Mamba · LoRA"]
    G3 --> G4["Gen IV: Frontier AI<br/>Diffusion & Flow Matching<br/>RLHF/DPO/GRPO · Test-Time Search"]
```

---

### Generation I — Foundations & Classical Deep Learning (1950s–2016)

| # | Architecture & Live Sim | Prior Bottleneck | Key Optimization Breakthrough | Famous Models |
| :-: | :--- | :--- | :--- | :--- |
| **01** | [**Linear & Logistic Regression**](https://eabhisoft.github.io/ai-visual-lab/#ai-01) | Hand-coded expert rules broke on noisy real-world data. | Differentiable convex loss + iterative Gradient Descent ($\theta \leftarrow \theta - \eta\nabla L$). | OLS, Perceptron (1958), GLMs / Softmax heads |
| **02** | [**DNN, Backprop & ResNet**](https://eabhisoft.github.io/ai-visual-lab/#ai-02) | Linear models fail on XOR; deep Sigmoid nets suffer vanishing gradients ($0.25^L \to 0$). | Reverse-mode Backprop + ReLU + **Residual Skip Highways** ($y = x + F(x)$, $\partial y/\partial x = I + F'$). | Backprop MLP (1986), VGG, **ResNet-152 (2015)**, SwiGLU FFNs |
| **03** | [**CNN & Feature Maps**](https://eabhisoft.github.io/ai-visual-lab/#ai-03) | Dense MLPs need 150M+ weights on layer 1 of a 224px image & ignore spatial locality. | **Sliding shared $K\times K$ kernels** (translation equivariance): $O(K^2 C_{\text{in}} C_{\text{out}})$ independent of resolution! | **LeNet-5**, **AlexNet (2012)**, ResNet, ConvNeXt, YOLO |
| **04** | [**RNN, LSTM & Vanishing Gradients**](https://eabhisoft.github.io/ai-visual-lab/#ai-04) | Vanilla RNNs multiply $W_{hh}$ every step, erasing memory after ~10 tokens. | **Additive Cell-State Highway** $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$ — yet $O(T)$ sequential steps still stall GPUs! | **LSTM (1997)**, GRU, Seq2Seq + Bahdanau Attention |

---

### Generation II — The Transformer Revolution (2017–2024)

| # | Architecture & Live Sim | Prior Bottleneck | Key Optimization Breakthrough | Famous Models |
| :-: | :--- | :--- | :--- | :--- |
| **05** | [**Attention Is All You Need**](https://eabhisoft.github.io/ai-visual-lab/#ai-05) | Sequential $O(T)$ RNN recurrence blocked GPU parallelism and long-range recall. | **Scaled Dot-Product Self-Attention** $\text{softmax}(QK^T/\sqrt{d_k})V$: $O(1)$ direct token routing in parallel GEMMs; $1/\sqrt{d_k}$ stops Softmax saturation! | **Transformer (2017)**, BERT, **GPT-1/2/3/4**, T5, ViT, AlphaFold 2 |
| **06** | [**3D RoPE (Rotary Embeddings)**](https://eabhisoft.github.io/ai-visual-lab/#ai-06) | Additive positional vectors mix semantics with position and break on long contexts. | Rotate $(Q, K)$ pairs in 2D complex planes by $m\theta_i$: $(R_m q)^T (R_n k) = q^T R_{n-m} k$ depends *strictly* on relative offset $(m-n)$! | RoFormer, **LLaMA 1/2/3**, Mistral, Gemma, Gemini, Qwen, DeepSeek |
| **07** | [**Decoding & KV-Cache (MHA→GQA→MLA)**](https://eabhisoft.github.io/ai-visual-lab/#ai-07) | Recomputing attention costs $O(T^3)$; raw MHA KV-Cache overflows 80GB H100 VRAM at 128K context! | **GQA** shares K/V across 8 Query heads (8× smaller); **DeepSeek MLA** projects K/V into a compressed latent vector (>93% VRAM savings)! | GPT-4, Claude, **LLaMA-3 (GQA)**, **DeepSeek-V2/V3 (MLA)** |

---

### Generation III — Hardware-Aware Efficiency & Architectural Frontiers (2021–2026)

| # | Architecture & Live Sim | Prior Bottleneck | Key Optimization Breakthrough | Famous Models |
| :-: | :--- | :--- | :--- | :--- |
| **08** | [**FlashAttention (HBM vs. SRAM)**](https://eabhisoft.github.io/ai-visual-lab/#ai-08) | Standard attention thrashes slow 3.3 TB/s HBM writing gigantic $N\times N$ score matrices. | **Tiled On-Chip SRAM Online Softmax**: 100% exact math, zero intermediate HBM writes, $O(N)$ memory, 2–4× faster wall clock! | **FlashAttention-1/2/3**, Ring Attention, universal PyTorch/JAX default |
| **09** | [**Sparse Mixture of Experts (MoE)**](https://eabhisoft.github.io/ai-visual-lab/#ai-09) | Dense 600B+ models force every token through 100% of FFN weights. | **Conditional Top-$K$ Token Router**: decouple total capacity (671B) from active per-token FLOPs (37B = 5.5%) with load balancing! | Switch Transformer, **Mixtral 8×7B**, **Gemini 1.5/2.5**, **DeepSeek-V3** |
| **10** | [**Mamba / Selective SSM**](https://eabhisoft.github.io/ai-visual-lab/#ai-10) | Quadratic $O(N^2)$ attention & growing KV-Caches choke million-token continuous streams. | Make continuous SSM discretization $\Delta(x_t)$ **input-selective**: $O(N)$ parallel scan training + **$O(1)$ constant memory** at decode! | S4, **Mamba / Mamba-2**, **Jamba**, Zamba, Nemotron-H |
| **11** | [**LoRA & QLoRA (3D)**](https://eabhisoft.github.io/ai-visual-lab/#ai-11) | Full fine-tuning of a 70B LLM needs >800GB VRAM and duplicates 140GB checkpoints per task. | Freeze $W_0$ and train tiny rank-$r$ adapters $W = W_0 + BA$ ($B=0$ init): <1% trainable weights, **0 ms** extra latency once merged! | **LoRA**, **QLoRA**, DoRA, S-LoRA multi-tenant serving |

---

### Generation IV — Generative Media, Alignment & Reasoning AI (2020–2026)

| # | Architecture & Live Sim | Prior Bottleneck | Key Optimization Breakthrough | Famous Models |
| :-: | :--- | :--- | :--- | :--- |
| **12** | [**Diffusion & Flow Matching**](https://eabhisoft.github.io/ai-visual-lab/#ai-12) | GANs suffer mode collapse; classic DDPM requires 500–1,000 noisy curved denoising steps. | Reverse noise via Diffusion Transformers (DiT) + **straight Rectified Flow velocity fields** for crisp 10–25 step synthesis! | **Stable Diffusion 3**, **FLUX.1**, **Sora**, **Veo**, Imagen 3, AlphaFold 3 |
| **13** | [**RLHF, DPO & GRPO**](https://eabhisoft.github.io/ai-visual-lab/#ai-13) | Next-token likelihood ≠ helpfulness or mathematical truth; PPO requires 4 giant models in VRAM. | **DPO** removes the Reward Model; **GRPO** eliminates the Critic network via group-relative verifiable rewards $A_i = (r_i - \mu)/\sigma$! | InstructGPT, Claude (Constitutional AI), LLaMA-3 (DPO), **DeepSeek-R1 (GRPO)** |
| **14** | [**Test-Time Compute (System 2 AI)**](https://eabhisoft.github.io/ai-visual-lab/#ai-14) | Pre-training hits finite internet-text walls; reflex answers fail on Olympiad math & coding. | **Second Scaling Law**: RL-trained Chain-of-Thought verification, self-correction & backtracking scaling smoothly with $\log(\text{Thinking Tokens})$! | **OpenAI o1 / o3**, **DeepSeek-R1**, **Gemini 2.5 Pro Thinking**, **Claude 3.7/4** |

---

## Running Locally

Zero build step, zero bundlers—pure HTML5 Canvas, WebGL GLSL, and ES6:

```bash
git clone https://github.com/eAbhiSoft/ai-visual-lab.git
cd ai-visual-lab
python3 -m http.server 8000
# Open http://localhost:8000
```

## License & Copyright

[![License: eAbhiSoft EASL-1.0](https://img.shields.io/badge/License-eAbhiSoft_EASL--1.0-6366f1?style=flat-square)](https://eabhisoft.github.io/eAbhiSoft/license.html)

**Copyright © 2018–2026 [eAbhiSoft](https://eabhisoft.github.io/eAbhiSoft/) — Founded by [Abhinav Jha (`aBITnav`)](https://github.com/aBITnav)**

This project is an official artifact under the **eAbhiSoft** umbrella, licensed under the **[eAbhiSoft Public License v1.0 (`EASL-1.0`)](LICENSE)** (`LicenseRef-EASL-1.0`) — see [COPYRIGHT.md](COPYRIGHT.md), [NOTICE](NOTICE), and the [Interactive License Portal](https://eabhisoft.github.io/eAbhiSoft/license.html).
