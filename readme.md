# Awesome Streaming Motion Generation

A curated collection of papers, code, and resources on **Streaming / Real-Time Human Motion Generation** — covering skeleton/SMPL-level motion synthesis driven by dynamic text streams, online generation, and long-horizon sequential production.

> **Related:** [Streaming Video Generation](streaming_video_generation.md) · [Task Definition](task_definition.md) · [Data & Training Guide](streaming_motion_generation.md)

---

## Table of Contents

- [Task Overview](#task-overview)
- [Papers: Streaming Motion Generation](#papers-streaming-motion-generation)
- [Papers: Streaming Video Generation](#papers-streaming-video-generation)
- [Key Technical Paradigms](#key-technical-paradigms)
- [Datasets & Benchmarks](#datasets--benchmarks)
- [Evaluation Metrics](#evaluation-metrics)

---

## Task Overview

**Streaming Motion Generation** is the task of continuously synthesizing human skeleton motion in an **online, causal, and low-latency** fashion, conditioned on a temporally varying text prompt stream.

Unlike offline text-to-motion generation (which processes a fixed text and produces a full sequence at once), streaming generation outputs frames **incrementally** — like a video stream — as text prompts change in real time:

```
Offline:   "a person walks forward" (T=3s) → [frame_1 ... frame_90]  (all at once)

Streaming: "walk" → "turn left" → "run" → ...
           frame_1 → frame_2 → ... → frame_N → ...  (real-time, infinite length)
```

**Core constraints:** causality (no future frames), low latency (≥ 20 FPS), arbitrary length.

**Applications:** game NPC control · humanoid robot motion planning · virtual avatar driving · real-time animation preview · VR/AR interaction

See [task_definition.md](task_definition.md) for the full formal definition, training paradigms, and inference pipeline.

---

## Papers: Streaming Motion Generation

> Skeleton/SMPL-level human motion, 2024–2026. Sorted by most recent version (descending).

| # | Paper | Date | Venue | Open Source |
|---|-------|------|-------|:-----------:|
| 1 | [MotionBricks](#1-motionbricks) | Apr 2026 | — | ✅ |
| 2 | [ActionPlan](#2-actionplan) | Mar 2026 | — | ✅ |
| 3 | [PRISM](#3-prism) | Mar 2026 | — | — |
| 4 | [CMDM](#4-cmdm) | Feb 2026 | CVPR 2026 | ✅ |
| 5 | [FloodDiffusion](#5-flooddiffusion) | Dec 2024 | — | ✅ |
| 6 | [LILAC](#6-lilac) | Oct 2025 | — | — |
| 7 | [Causal Motion Tokenizer](#7-causal-motion-tokenizer) | Oct 2025 | ICCV 2025W | — |
| 8 | [MotionStreamer](#8-motionstreamer) | Mar 2025 | ICCV 2025 | ✅ |
| 9 | [DART / DartControl](#9-dart--dartcontrol) | Oct 2024 | ICLR 2025 | ✅ |
| 10 | [MotionPCM](#10-motionpcm) | Jan 2025 | — | — |
| 11 | [MotionLCM](#11-motionlcm) | Apr 2024 | ECCV 2024 | ✅ |

---

### 1. MotionBricks

**Scalable Real-Time Motions with Modular Latent Generative Model and Smart Primitives**

- **Date:** Apr 2026 (arXiv:2604.24833 v1) · NVIDIA Research
- **Summary:** Production-grade real-time motion generation at scale. Two core contributions: ① **Modular Latent Generative Model** trained on 350K+ motion clips (private dataset), achieving state-level motion quality; ② **Smart Primitives** — a unified, plug-and-play interface for motion skills (navigation, style switching, object interaction) that compose like building blocks. Benchmarked at **15,000 FPS with 2 ms latency**. Integrated into NVIDIA GR00T Whole-Body Control for humanoid robots.
- **Links:** [Paper](https://arxiv.org/abs/2604.24833) · [Project](https://nvlabs.github.io/motionbricks/) · [Code](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/main/motionbricks) · [PDF](papers/streaming_motion_generation/MotionBricks_Scalable_Real-Time_Motions_with_Modular_Latent_Generative_Model_and_Smart_Primitives.pdf)

---

### 2. ActionPlan

**Future-Aware Streaming Motion Synthesis via Frame-Level Action Planning**

- **Date:** 13 Mar 2026 (arXiv:2603.13500 v1)
- **Summary:** A single Motion Diffusion model that unifies real-time streaming and high-quality offline generation. Key idea: predict a per-frame text latent vector as a dense semantic anchor (action plan), guiding denoising with joint semantic + motion conditioning. Achieves 5.25× speedup over the best streaming baseline with 18% FID improvement. Deployed on Unitree G1 humanoid robot.
- **Links:** [Paper](https://arxiv.org/abs/2603.13500) · [Project](https://coral79.github.io/ActionPlan/) · [Code](https://github.com/Coral79/ActionPlan-Code) · [PDF](papers/streaming_motion_generation/ActionPlan_Future-Aware_Streaming_Motion_Synthesis_via_Frame-Level_Action_Planning.pdf)

---

### 3. PRISM

**Streaming Human Motion Generation with Per-Joint Latent Decomposition**

- **Date:** 9 Mar 2026, latest: 10 Mar 2026 (arXiv:2603.08590 v2)
- **Summary:** Each body joint occupies an independent token forming a time × joint 2D grid, compressed by a Causal VAE with forward kinematics supervision. A Latent Flow Matching DiT unifies text-to-motion, pose-conditioned generation, and AR streaming synthesis via noise-free conditioning injection. Generates 10+ consecutive long sequences from ~360 training frames without drift.
- **Links:** [Paper](https://arxiv.org/abs/2603.08590) · [PDF](papers/streaming_motion_generation/PRISM_Streaming_Human_Motion_Generation_with_Per-Joint_Latent_Decomposition.pdf)

---

### 4. CMDM

**Causal Motion Diffusion Models for Autoregressive Motion Generation**

- **Date:** Feb 2026, latest: 25 Feb 2026 (arXiv:2602.22594) · **CVPR 2026**
- **Summary:** Proposes Motion-Language-Aligned Causal VAE (MAC-VAE) to encode motion into causal temporal representations, then trains an AR Diffusion Transformer with Causal Diffusion Forcing and frame-level causal uncertainty sampling. Supports text-to-motion, streaming synthesis, and long-horizon generation. Outperforms existing methods on HumanML3D and SnapMoGen while significantly reducing inference latency.
- **Links:** [Paper](https://arxiv.org/abs/2602.22594) · [Project](https://yu1ut.com/CMDM-HP/) · [Code](https://github.com/YU1ut/CMDM) · [PDF](papers/streaming_motion_generation/CMDM_Causal_Motion_Diffusion_Models_for_Autoregressive_Motion_Generation.pdf)

---

### 5. FloodDiffusion

**Tailored Diffusion Forcing for Streaming Motion Generation**

- **Date:** 3 Dec 2024, latest: 6 Feb 2026 (arXiv:2512.03520 v2)
- **Summary:** Streaming text-driven human motion generation built on the Diffusion Forcing framework, with three motion-specific improvements: bidirectional attention (replacing causal masks) + lower-triangular timestep scheduler + continuous time-varying text condition injection. Achieves FID 0.057 on HumanML3D at ~50 FPS. A Tiny variant is available for low-latency deployment.
- **Links:** [Paper](https://arxiv.org/abs/2512.03520) · [Project](https://shandaai.github.io/FloodDiffusion/) · [Code](https://github.com/ShandaAI/FloodDiffusion) · [Model](https://huggingface.co/ShandaAI/FloodDiffusion) · [PDF](papers/streaming_motion_generation/FloodDiffusion_Tailored_Diffusion_Forcing_for_Streaming_Motion_Generation.pdf)

---

### 6. LILAC

**Long-sequence Incremental Low-latency Arbitrary Motion Stylization via Streaming VAE-Diffusion with Causal Decoding**

- **Date:** 17 Oct 2025 (arXiv:2510.15392 v1)
- **Summary:** Extends a high-performance offline arbitrary motion stylization framework to an online streaming setting. Uses a sliding-window causal design in latent space plus decoded motion feature injection — no future frames required, no diffusion architecture changes — enabling real-time long-sequence arbitrary motion stylization.
- **Links:** [Paper](https://arxiv.org/abs/2510.15392) · [PDF](papers/streaming_motion_generation/LILAC_Long-sequence_Incremental_Low-latency_Arbitrary_Motion_Stylization.pdf)

---

### 7. Causal Motion Tokenizer

**Causal Motion Tokenizer for Streaming Motion Generation**

- **Date:** Oct 2025 · **ICCV 2025 Workshop (I-HFM)**
- **Summary:** Builds a Causal Motion Tokenizer using causal convolutions (RVQ-VAE style), enhancing long-sequence handling and ensuring smooth transitions between clips. Paired with a Masked Transformer + Residual Transformer for efficient motion token generation. Achieves state-of-the-art streaming motion synthesis quality.
- **Links:** [Paper (CVF)](https://openaccess.thecvf.com/content/ICCV2025W/I-HFM/papers/Jiang_Causal_Motion_Tokenizer_for_Streaming_Motion_Generation_ICCVW_2025_paper.pdf) · [PDF](papers/streaming_motion_generation/Causal_Motion_Tokenizer_for_Streaming_Motion_Generation.pdf)

---

### 8. MotionStreamer

**Streaming Motion Generation via Diffusion-based Autoregressive Model in Causal Latent Space**

- **Date:** 19 Mar 2025, latest: 7 Aug 2025 (arXiv:2503.15451 v3) · **ICCV 2025**
- **Summary:** Proposes the Causal Temporal AutoEncoder (Causal TAE) for AR streaming generation in a continuous causal latent space. Continuous latents avoid the information loss and error accumulation of VQ discretization; causal dependency modeling leverages historical motion for online decoding, supporting arbitrary-length streaming and real-time prompt switching.
- **Links:** [Paper](https://arxiv.org/abs/2503.15451) · [Project](https://zju3dv.github.io/MotionStreamer/) · [Code](https://github.com/zju3dv/MotionStreamer) · [PDF](papers/streaming_motion_generation/MotionStreamer_Streaming_Motion_Generation_via_Diffusion-based_Autoregressive_Model_in_Causal_Latent_Space.pdf)

---

### 9. DART / DartControl

**A Diffusion-Based Autoregressive Motion Model for Real-Time Text-Driven Motion Control**

- **Date:** 7 Oct 2024, latest: 14 Apr 2025 (arXiv:2410.05260 v3) · **ICLR 2025**
- **Summary:** Jointly conditions on motion history and text in a Latent Diffusion framework to learn a compact Motion Primitive space, achieving >300 FPS real-time generation (RTX 4090). Supports diverse control applications: waypoint target tracking, motion interpolation, and human-scene interaction. One of the fastest streaming skeleton motion generation methods published.
- **Links:** [Paper](https://arxiv.org/abs/2410.05260) · [Project](https://zkf1997.github.io/DART/) · [Code](https://github.com/zkf1997/DART) · [PDF](papers/streaming_motion_generation/DartControl_A_Diffusion-Based_Autoregressive_Motion_Model_for_Real-Time_Text-Driven_Motion_Control.pdf)

---

### 10. MotionPCM

**Real-Time Motion Synthesis with Phased Consistency Model**

- **Date:** 31 Jan 2025, latest: 8 Mar 2025 (arXiv:2501.19083 v2)
- **Summary:** Proposes the Phased Consistency Model (PCM), which applies consistency distillation to the diffusion process in phases, achieving high-quality real-time motion synthesis in latent space with fewer inference steps — bridging the gap between high-compute diffusion models and real-time requirements.
- **Links:** [Paper](https://arxiv.org/abs/2501.19083) · [PDF](papers/streaming_motion_generation/MotionPCM_Real-Time_Motion_Synthesis_with_Phased_Consistency_Model.pdf)

---

### 11. MotionLCM

**Real-time Controllable Motion Generation via Latent Consistency Model**

- **Date:** 30 Apr 2024, latest: 30 Dec 2024 (arXiv:2404.19759 v3) · **ECCV 2024**
- **Summary:** First work to bring Latent Consistency Models (LCM) to controllable human motion generation, achieving real-time generation with single/few-step inference. With Motion ControlNet, it directly accepts explicit control signals (initial pose, etc.) in latent space, maintaining strong generation and control quality at real-time efficiency.
- **Links:** [Paper](https://arxiv.org/abs/2404.19759) · [Project](https://dai-wenxun.github.io/MotionLCM-page/) · [Code](https://github.com/Dai-Wenxun/MotionLCM) · [PDF](papers/streaming_motion_generation/MotionLCM_Real-time_Controllable_Motion_Generation_via_Latent_Consistency_Model.pdf)

---

## Papers: Streaming Video Generation

> General video streaming methods (Forcing series), systems/infrastructure, and streaming Avatar / Talking-Head video generation, 2025–2026.

See [streaming_video_generation.md](streaming_video_generation.md) for full paper details.

| # | Paper | Date | Venue | Category | Open Source |
|---|-------|------|-------|----------|:-----------:|
| 1 | LongLive-2.0 | May 2026 | — | System | ✅ |
| 2 | EchoAvatar | May 2026 | — | Avatar | — |
| 3 | AvatarForcing | Mar 2026 | — | Avatar | — |
| 4 | Diagonal Distillation | Mar 2026 | ICLR 2026 | Forcing | ✅ |
| 5 | Helios | Mar 2026 | — | System | ✅ |
| 6 | Causal Forcing | Feb 2026 | ICML 2026 | Forcing | ✅ |
| 7 | Context Forcing | Feb 2026 | — | Forcing | ✅ |
| 8 | Light Forcing | Feb 2026 | — | Forcing | ✅ |
| 9 | EchoTorrent | Feb 2026 | — | Avatar | — |
| 10 | Live Avatar | Dec 2025 | — | Avatar | ✅ |
| 11 | Reward Forcing | Dec 2025 | CVPR 2026 Highlight | Forcing | ✅ |
| 12 | Knot Forcing | Dec 2025 | — | Avatar | — |
| 13 | StreamAvatar | Dec 2025 | — | Avatar | — |
| 14 | JoyStreamer-Flash | Dec 2025 | — | Avatar | — |
| 15 | StreamDiffusionV2 | Nov 2025 | MLSys 2026 | System | ✅ |
| 16 | MotionStream | Nov 2025 | — | Motion-Ctrl Video | ✅ |
| 17 | Rolling Forcing | Sep 2025 | ICLR 2026 | Forcing | ✅ |
| 18 | LongLive | Sep 2025 | — | System | ✅ |
| 19 | Self-Forcing ⭐ | Jun 2025 | NeurIPS 2025 Spotlight | Forcing | ✅ |

> ⭐ **Self-Forcing** is the seminal work that established the Forcing paradigm for streaming video generation.

---

## Key Technical Paradigms

| Paradigm | Representative Works | Latency | Quality | Key Idea |
|----------|---------------------|---------|---------|----------|
| **AR + Diffusion Head** | MotionStreamer, CMDM | Medium | High | Autoregressive latent prediction + diffusion decoding head |
| **Diffusion Forcing** | FloodDiffusion | Medium | High | Lower-triangular noise schedule; bidirectional attention with implicit causality |
| **Consistency Distillation** | MotionLCM, MotionPCM | Low | Medium | Distill offline diffusion into 1–4 step consistency model |
| **Motion Primitive AR** | DART / DartControl | Medium | High | Coarse-grained primitives; error propagation path is short |
| **Causal VAE + Streaming Decode** | LILAC, PRISM | Low–Medium | High | Causal encoder; incremental latent decoding |
| **Action Planning** | ActionPlan | Low | High | Predict per-frame semantic anchor first, then denoise |
| **Modular Primitives** | MotionBricks | Ultra-low (2 ms) | High | Plug-and-play skill composition at production scale |

---

## Datasets & Benchmarks

| Dataset | Scale | Annotation | Primary Use |
|---------|-------|-----------|-------------|
| **HumanML3D** | 14,616 motions / 44,970 texts | Sequence-level text | Core benchmark for text→motion quality (FID, R-Precision) |
| **BABEL** | AMASS subset, frame-level | Frame-aligned multi-segment text | Streaming / online generation evaluation |
| **KIT-ML** | 3,911 motions / 6,278 texts | Sequence-level text | Supplementary benchmark (gait-heavy) |
| **SnapMoGen** | 20,450 motions, 4–12 s each | 6 descriptions/motion (avg. 48 words) | Fine-grained expressive motion generation (NeurIPS 2025) |
| **100STYLE** | 100-style mocap sequences | Style labels | Motion stylization benchmark |
| **AMASS** | 40+ hours raw mocap | Skeleton only (no text) | Source for HumanML3D / BABEL |

**Data hierarchy:**
```
AMASS (raw mocap, continuous, 40+ hours)
  ├── HumanML3D: segmented + sequence-level text (avg 7s, 14,616 clips)
  └── BABEL: long sequences + frame-level multi-segment text  ← key for streaming
```

---

## Evaluation Metrics

### Generation Quality (aligned with offline baselines)

| Metric | Description | Better |
|--------|-------------|--------|
| **FID** | Fréchet distance between generated and real distributions | ↓ lower |
| **R-Precision (R@1/3/5)** | Text–motion retrieval accuracy; measures semantic alignment | ↑ higher |
| **MM-Dist** | Mean multimodal distance between text and motion features | ↓ lower |
| **Diversity** | Variance of generated motions | ↑ toward GT |
| **MModality** | Diversity of motions for the same text | ↑ toward GT |

### Streaming-Specific Metrics

| Metric | Description |
|--------|-------------|
| **FPS** | Frames per second; ≥ 20 FPS is considered real-time |
| **TTFF** | Time to first frame — latency from text input to first output frame |
| **Transition Smoothness** | Motion continuity at text-switch boundaries (joint velocity/acceleration) |
| **Text Adherence (streaming)** | How quickly and accurately the model responds to new text prompts |
| **Long-horizon FID** | FID on sequences >10 segments; measures error accumulation |

---

## Citation

If you find this repository useful, please consider starring ⭐ it and citing the relevant papers.

---

## Contributing

Pull requests are welcome! Please follow the existing format when adding new papers:
- Add an entry to the quick-index table
- Add a full paper section with date, venue, summary, and links
- Add the PDF to `papers/streaming_motion_generation/` if available

---

## License

This repository is for academic research purposes only.
