# 流式实时视频生成 (Streaming / Real-Time Video Generation) 论文汇总

> 聚焦通用视频流式生成方法（Forcing 系列）、系统/基础设施，以及流式 Avatar / Talking-Head 视频生成
> 覆盖时间：2025 – 2026 年 6 月 | 按发表时间倒序排列

---

## 快速索引

| # | 论文 | 时间 | 会议 | 类别 | 开源 |
|---|------|------|------|------|------|
| 1 | LongLive-2.0 | 2026.05 | — | 系统基础设施 | ✅ |
| 2 | EchoAvatar | 2026.05 | — | Avatar | — |
| 3 | AvatarForcing | 2026.03 | — | Avatar | — |
| 4 | Diagonal Distillation | 2026.03 | ICLR 2026 | Forcing | ✅ |
| 5 | Helios | 2026.03 | — | 系统基础设施 | ✅ |
| 6 | Causal Forcing | 2026.02 | ICML 2026 | Forcing | ✅ |
| 7 | Context Forcing | 2026.02 | — | Forcing | ✅ |
| 8 | Light Forcing | 2026.02 | — | Forcing | ✅ |
| 9 | EchoTorrent | 2026.02 | — | Avatar / 多模态 | — |
| 10 | Live Avatar | 2025.12 | — | Avatar | ✅ |
| 11 | Reward Forcing | 2025.12 | CVPR 2026 Highlight | Forcing | ✅ |
| 12 | Knot Forcing | 2025.12 | — | Avatar | — |
| 13 | StreamAvatar | 2025.12 | — | Avatar | — |
| 14 | JoyStreamer-Flash | 2025.12 | — | Avatar | — |
| 15 | StreamDiffusionV2 | 2025.11 | MLSys 2026 | 系统基础设施 | ✅ |
| 16 | MotionStream | 2025.11 | — | 运动控制视频 | ✅ |
| 17 | Rolling Forcing | 2025.09 | ICLR 2026 | Forcing | ✅ |
| 18 | LongLive | 2025.09 | — | 系统基础设施 | ✅ |
| 19 | Self-Forcing | 2025.06 | NeurIPS 2025 Spotlight | Forcing | ✅ |

---

## 论文详情

### 1. LongLive-2.0: An NVFP4 Parallel Infrastructure for Long Video Generation
- **时间**：2026 年 5 月（arXiv:2605.18739）
- **类别**：系统基础设施
- **简介**：首个用于长视频生成全链路（训练 + 推理）的 NVFP4 并行基础设施。提出 Balanced SP（序列并行 AR 训练），将 clean-history 与 noisy-target 时序块配对分布到各 rank，结合 NVFP4 精度降低显存并加速 GEMM；在 Blackwell GPU 上实现 W4A4 推理 + NVFP4 KV cache。训练加速 2.15×，推理加速 1.84×，LongLive-2.0-5B 达到 45.7 FPS。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2605.18739)
  - [代码 (GitHub)](https://github.com/NVlabs/LongLive) ✅ 开源（NVIDIA Labs）

---

### 2. EchoAvatar: Real-time Generative Avatar Animation from Audio Streams
- **时间**：2026 年 5 月（arXiv:2605.28272）
- **类别**：Avatar
- **简介**：统一实时流式 Avatar 动画框架，以实时音频流为输入，用因果运动 Tokenizer 进行高质量 AR 合成，同时支持语音与音乐两类场景。使用 Apple ARKit blendshape schema 驱动数字 Avatar，含手指运动合成与时序平滑模块。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/html/2605.28272v1)

---

### 3. AvatarForcing: One-Step Streaming Talking Avatars via Local-Future Sliding-Window Denoising
- **时间**：2026 年 3 月（arXiv:2603.14331）
- **类别**：Avatar
- **简介**：固定滑动窗口内对异质噪声级别的帧一步联合去噪，每步固定延迟 34 ms/帧。引入 Dual-Anchor Temporal Forcing：Style Anchor（RoPE 重索引使参考图保持固定相对位置）+ Temporal Anchor（复用近期 clean block 保证平滑过渡），通过两阶段流式蒸馏（离线 ODE backfill + DMD）实现实时单步推理。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/html/2603.14331v1)

---

### 4. Streaming Autoregressive Video Generation via Diagonal Distillation
- **时间**：2026 年 3 月（arXiv:2603.09488）| **ICLR 2026**
- **类别**：Forcing
- **简介**：非对称生成策略——对早期 chunk 分配更多去噪步骤，后续 chunk 以部分去噪结果为条件继承外观信息，引入隐式光流建模在严格步数约束下保持运动质量。生成 5 秒视频仅需 2.61 秒（31 FPS），比未蒸馏模型快 277×。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2603.09488)
  - [代码 (GitHub)](https://github.com/Sphere-AI-Lab/diagdistill) ✅ 开源

---

### 5. Helios: Real Real-Time Long Video Generation Model
- **时间**：2026 年 3 月（arXiv:2603.04379）
- **类别**：系统基础设施
- **简介**：首个 14B 视频生成模型在单 H100 上达到 19.5 FPS 并支持分钟级生成，且不依赖 KV-cache、稀疏/线性注意力、量化等常用加速手段，也不依赖 self-forcing、error-bank、关键帧采样等抗漂移启发式方法。统一 T2V / I2V / V2V 任务，图像扩散规模的批量大小在 80 GB 显存内训练。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2603.04379)
  - [项目页](https://pku-yuangroup.github.io/Helios-Page/)
  - [代码 (GitHub)](https://github.com/PKU-YuanGroup/Helios) ✅ 开源

---

### 6. Causal Forcing: Autoregressive Diffusion Distillation Done Right for High-Quality Real-Time Interactive Video Generation
- **时间**：2026 年 2 月（arXiv:2602.02214）| **ICML 2026**
- **类别**：Forcing
- **简介**：指出从双向 teacher 蒸馏 AR student 时 ODE 初始化的理论缺陷——违反帧级单射条件，导致 conditional-expectation 解退化。提出以 AR teacher 初始化再应用 DMD，在相同训练预算下视觉质量与运动动态显著优于 Self Forcing，单 RTX 4090 实时流式生成。
- **亮点**：Forcing 系列中理论分析最为深入的工作。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2602.02214)
  - [项目页](https://thu-ml.github.io/CausalForcing.github.io/)
  - [代码 (GitHub)](https://github.com/thu-ml/Causal-Forcing) ✅ 开源

---

### 7. Context Forcing: Consistent Autoregressive Video Generation with Long Context
- **时间**：2026 年 2 月（arXiv:2602.06028）
- **类别**：Forcing
- **简介**：现有 streaming tuning 用短上下文 teacher 监督长上下文 student，造成结构性 teacher-student mismatch。Context Forcing 让长上下文 teacher 监督长上下文 student，消除监督 mismatch，有效上下文长度超过 20 秒（比 LongLive 等方法长 2-10×），在长视频一致性评测上超越现有 SOTA。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2602.06028)
  - [项目页](https://chenshuo20.github.io/Context_Forcing/)
  - [代码 (GitHub)](https://github.com/TIGER-AI-Lab/Context-Forcing) ✅ 开源

---

### 8. Light Forcing: Accelerating Autoregressive Video Diffusion via Sparse Attention
- **时间**：2026 年 2 月（arXiv:2602.04789）
- **类别**：Forcing
- **简介**：首个专为 AR 视频生成设计的稀疏注意力方案。Chunk-Aware Growth 机制量化各 chunk 贡献以分配稀疏度；Hierarchical Sparse Attention 分粗到细捕获历史与局部上下文。结合 FP8 量化与 LightVAE，在 RTX 5090 上达到 19.7 FPS（2.3× 端到端加速）。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2602.04789)
  - [代码 (GitHub)](https://github.com/chengtao-lv/LightForcing) ✅ 开源

---

### 9. EchoTorrent: Towards Swift, Sustained, and Streaming Multi-Modal Video Generation
- **时间**：2026 年 2 月（arXiv:2602.13669）
- **类别**：Avatar / 多模态
- **简介**：14B 混合注意力架构，4-NFE 推理，支持流式、无限时长、文本/图像/音频多模态驱动的人体视频生成。四重设计：Multi-Teacher Training（专家知识迁移）+ Adaptive CFG Calibration（ACC-DMD，单步消除冗余 CFG）+ Hybrid Long Tail Forcing（抑制流式时空退化）+ VAE Decoder Refiner（像素域优化）。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2602.13669)

---

### 10. Live Avatar: Streaming Real-time Audio-Driven Avatar Generation with Infinite Length
- **时间**：2025 年 12 月（arXiv:2512.04677）
- **类别**：Avatar
- **简介**：将 14B 扩散模型蒸馏为因果少步流式生成器，引入 Timestep-forcing Pipeline Parallelism（TPP）跨多 GPU 流水线并行打破 AR 推理瓶颈。5×H800 上实现 45 FPS、首帧延迟 1.21s 的无限长度音频驱动 Avatar 生成。另提出 GenBench 长序列评测基准。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2512.04677)
  - [代码 (GitHub)](https://github.com/Alibaba-Quark/LiveAvatar) ✅ 开源（Alibaba）

---

### 11. Reward Forcing: Efficient Streaming Video Generation with Rewarded Distribution Matching Distillation
- **时间**：2025 年 12 月（arXiv:2512.04678）| **CVPR 2026 Highlight**
- **类别**：Forcing
- **简介**：提出 EMA-Sink（将被逐出滑动窗口的 token 通过 EMA 更新融合，防止初始帧复制、保持长期一致性）和 Re-DMD（视觉-语言模型奖励加权的分布匹配蒸馏，偏向高动态输出样本），蒸馏出 4 步 AR 学生模型，实现 23.1 FPS 实时流式视频生成。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2512.04678)
  - [项目页](https://reward-forcing.github.io/)
  - [代码 (GitHub)](https://github.com/JaydenLyh/Reward-Forcing) ✅ 开源

---

### 12. Knot Forcing: Taming Autoregressive Video Diffusion Models for Real-time Infinite Interactive Portrait Animation
- **时间**：2025 年 12 月（arXiv:2512.21734）
- **类别**：Avatar
- **简介**：分块生成策略 + 参考图 KV cache 全局身份保持 + sliding window 局部时序建模，通过 Temporal Knot 模块在相邻 chunk 间重叠传播时序信息，解决 AR 视频错误积累与 chunk 边界不连续问题，实现实时无限长度人像动画。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2512.21734)

---

### 13. StreamAvatar: Streaming Diffusion Models for Real-Time Interactive Human Avatars
- **时间**：2025 年 12 月（arXiv:2512.22065）
- **类别**：Avatar
- **简介**：两阶段 AR 自适应 + 加速框架（AR 蒸馏 + 对抗精炼），引入 Reference Sink、Reference-Anchored Positional Re-encoding（RAPR）与 Consistency-Aware Discriminator，支持含手势与肢体动作的全身 Avatar 流式生成（突破以往仅头肩区域的限制）。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2512.22065)
  - [项目页](https://streamavatar.github.io/)

---

### 14. JoyStreamer-Flash: Real-time and Infinite Audio-Driven Avatar Generation with Autoregressive Diffusion
- **时间**：2025 年 12 月（arXiv:2512.11423）
- **类别**：Avatar
- **简介**：1.3B 因果 AR 架构，三项核心创新：Progressive Step Bootstrapping（PSB，为初始帧分配更多去噪步骤，稳定生成并降低错误积累）+ Motion Condition Injection（MCI，注入噪声污染的前帧增强时序一致性）+ Unbounded RoPE via Cache-Resetting（URCR，动态位置编码支持无限长度生成）。单 GPU 实现 16 FPS。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2512.11423)

---

### 15. StreamDiffusionV2: A Streaming System for Dynamic and Interactive Video Generation
- **时间**：2025 年 11 月（arXiv:2511.07399）| **MLSys 2026**
- **类别**：系统基础设施
- **简介**：SLO-aware 批调度器 + 块调度器，结合 sink-token 引导的 rolling KV cache 与运动感知噪声控制器，支持跨去噪步骤和网络层的流水线并行，实现近线性 FPS 扩展。14B 模型在 4×H100 上首帧延迟 0.5s、达 58.28 FPS，1.3B 模型达 64.52 FPS（均无 TensorRT/量化）。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2511.07399)
  - [项目页](https://streamdiffusionv2.github.io/)
  - [代码 (GitHub)](https://github.com/chenfengxu714/StreamDiffusionV2) ✅ 开源

---

### 16. MotionStream: Real-Time Video Generation with Interactive Motion Controls
- **时间**：2025 年 11 月（arXiv:2511.01266）
- **类别**：运动控制视频
- **简介**：在文本到视频模型基础上加入运动控制（轨迹绘制、摄像机控制、运动迁移），通过 Self Forcing + Distribution Matching Distillation 蒸馏为因果学生模型，配合滑动窗口因果注意力 + Attention Sink，单 GPU 最高 29 FPS 实时流式生成，支持无限长度输出。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2511.01266)
  - [代码 (GitHub)](https://github.com/alex4727/motionstream) ✅ 开源

---

### 17. Rolling Forcing: Autoregressive Long Video Diffusion in Real Time
- **时间**：2025 年 9 月（arXiv:2509.25161）| **ICLR 2026**
- **类别**：Forcing
- **简介**：设计联合去噪方案——同时对多帧去噪并赋予递增噪声级别，放松严格帧间因果性以抑制错误积累。结合 rolling-window 策略互相精炼相邻帧，引入 Attention Sink 机制在数千帧范围内保持全局上下文，单 GPU 实时 16 FPS 生成多分钟视频。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2509.25161)
  - [项目页](https://kunhao-liu.github.io/Rolling_Forcing_Webpage/)
  - [代码 (GitHub)](https://github.com/TencentARC/RollingForcing) ✅ 开源（Tencent ARC）

---

### 18. LongLive: Real-time Interactive Long Video Generation
- **时间**：2025 年 9 月（arXiv:2509.22622）
- **类别**：系统基础设施
- **简介**：帧级 AR 框架，集成 KV-recache 机制（新 prompt 触发 KV 状态刷新支持平滑切换）、Streaming Long Tuning（训练测试对齐）、短窗口注意力 + 帧级 Attention Sink 保持长程一致性。1.3B 模型仅需 32 GPU-days 微调即可生成至 240 秒视频，单 H100 达 20.7 FPS。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2509.22622)
  - [代码 (GitHub)](https://github.com/NVlabs/LongLive) ✅ 开源（NVIDIA Labs）
  - [模型 (HuggingFace)](https://huggingface.co/Efficient-Large-Model/LongLive-1.3B)

---

### 19. Self-Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion
- **时间**：2025 年 6 月（arXiv:2506.08009）| **NeurIPS 2025 Spotlight**
- **类别**：Forcing
- **简介**：通过在训练时模拟推理期间的 AR rollout（配合 KV cache）消除 train-test 分布 mismatch，结合随机梯度截断策略稳定训练，引入 rolling KV cache 支持高效 AR 外推，并应用 DMD 蒸馏少步模型。单 H100 约 16 FPS / 单 4090 约 10 FPS 生成 480P 视频，首帧延迟 ~0.8s。
- **亮点**：流式视频生成 Forcing 系列方法的奠基之作。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2506.08009)
  - [项目页](https://self-forcing.github.io/)
  - [代码 (GitHub)](https://github.com/guandeh17/Self-Forcing) ✅ 开源
