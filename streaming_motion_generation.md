# 流式实时人体运动生成 (Streaming / Real-Time Motion Generation) 论文汇总

> 聚焦骨架/SMPL 级别的人体运动流式生成（文本驱动、在线合成、长时程生成）
> 覆盖时间：2024 – 2026 年 6 月 | 按 arXiv 最新版本日期倒序排列

---

## 快速索引

| # | 论文 | 首发时间 | 最新版本 | 会议 | 开源 |
|---|------|---------|---------|------|------|
| 1 | MotionBricks | 2026.04 | Apr 2026 (v1) | — | ✅ |
| 2 | ActionPlan | 2026.03 | 13 Mar 2026 (v1) | — | ✅ |
| 3 | PRISM | 2026.03 | 10 Mar 2026 (v2) | — | — |
| 4 | CMDM | 2026.02 | 25 Feb 2026 | CVPR 2026 | — |
| 5 | FloodDiffusion | 2024.12 | 6 Feb 2026 (v2) | — | ✅ |
| 6 | LILAC | 2025.10 | 17 Oct 2025 (v1) | — | — |
| 7 | Causal Motion Tokenizer | 2025.10 | Oct 2025 | ICCV 2025W | — |
| 8 | MotionStreamer | 2025.03 | 7 Aug 2025 (v3) | ICCV 2025 | ✅ |
| 9 | DART / DartControl | 2024.10 | 14 Apr 2025 (v3) | ICLR 2025 | ✅ |
| 10 | MotionPCM | 2025.01 | 8 Mar 2025 (v2) | — | — |
| 11 | MotionLCM | 2024.04 | 30 Dec 2024 (v3) | ECCV 2024 | ✅ |

---

## 论文详情

### 1. MotionBricks: Scalable Real-Time Motions with Modular Latent Generative Model and Smart Primitives
- **首发**：2026 年 4 月（arXiv:2604.24833 v1）| NVIDIA Research
- **简介**：面向生产级实时运动生成的大规模模块化框架。核心提出两个贡献：① **模块化隐变量生成主干（Modular Latent Generative Model）**，在 35 万+ 动作片段的大规模私有数据集上训练，实现状态级运动质量；② **Smart Primitives**，提供统一、可插拔的运动技能接口，像"积木"一样拼装导航、风格切换、物体交互等技能，无需专业动画师介入。系统实测吞吐达 **15,000 FPS、延迟仅 2ms**，是目前已发表的最快流式骨架运动生成方案之一。MotionBricks 已集成进 NVIDIA GR00T Whole-Body Control 平台，驱动人形机器人实时运动控制。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2604.24833)
  - [项目页](https://nvlabs.github.io/motionbricks/)
  - [代码 (GitHub)](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/main/motionbricks) ✅ 开源（GR00T 平台的一部分）

---

### 2. ActionPlan: Future-Aware Streaming Motion Synthesis via Frame-Level Action Planning
- **首发**：2026 年 3 月 13 日（arXiv:2603.13500 v1）
- **简介**：单一 Motion Diffusion 模型统一实时流式与高质量离线生成。核心：为每帧预测文本隐向量作为密集语义锚点（action plan），以语义 + 运动双重引导去噪。流式模式比最优基线快 5.25×，FID 提升 18%，已成功部署到 Unitree G1 人形机器人。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2603.13500)
  - [项目页](https://coral79.github.io/ActionPlan/)
  - [代码 (GitHub)](https://github.com/Coral79/ActionPlan-Code) ✅ 开源

---

### 2. PRISM: Streaming Human Motion Generation with Per-Joint Latent Decomposition
- **首发**：2026 年 3 月 9 日，**最新**：10 Mar 2026（arXiv:2603.08590 v2）
- **简介**：每个身体关节独立占据 Token，形成时间 × 关节的 2D 网格，由因果 VAE 配合前向运动学监督压缩。Latent Flow Matching DiT 通过 noise-free 条件注入，统一文本到运动、姿势条件生成和 AR 流式合成，训练于 ~360 帧可稳定生成 10+ 段连续长序列而不发生漂移。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2603.08590)

---

### 4. CMDM: Causal Motion Diffusion Models for Autoregressive Motion Generation
- **首发**：2026 年 2 月，**最新**：25 Feb 2026（arXiv:2602.22594）| **CVPR 2026**
- **简介**：提出 Motion-Language-Aligned Causal VAE（MAC-VAE）将运动编码为时序因果隐表征，在其上用 Causal Diffusion Forcing 训练 AR Diffusion Transformer，配合帧级因果不确定性采样调度。支持文本到运动生成、流式合成与长时程生成，在 HumanML3D 和 SnapMoGen 上超越现有方法并显著降低推理延迟。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2602.22594)
  - [项目页](https://yu1ut.com/CMDM-HP/)
  - [代码 (GitHub)](https://github.com/YU1ut/CMDM) ✅ 开源

---

### 5. FloodDiffusion: Tailored Diffusion Forcing for Streaming Motion Generation
- **首发**：2024 年 12 月 3 日，**最新**：6 Feb 2026（arXiv:2512.03520 v2）
- **简介**：基于 Diffusion Forcing 框架的流式文本驱动人体运动生成。针对运动领域定制三项改进：双向注意力（替代因果注意力）+ 下三角时间步调度器 + 连续时变文本条件注入，实现实时切换文本 prompt 的无缝流式输出。FID 达到 0.057（HumanML3D），推理约 50 FPS，另有 Tiny 版本适合低延迟部署。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2512.03520)
  - [项目页](https://shandaai.github.io/FloodDiffusion/)
  - [代码 (GitHub)](https://github.com/ShandaAI/FloodDiffusion) ✅ 开源
  - [模型 (HuggingFace)](https://huggingface.co/ShandaAI/FloodDiffusion)

---

### 6. LILAC: Long-sequence Incremental Low-latency Arbitrary Motion Stylization via Streaming VAE-Diffusion with Causal Decoding
- **首发**：2025 年 10 月 17 日，**最新**：17 Oct 2025（arXiv:2510.15392 v1）
- **简介**：将高性能离线任意运动风格化框架扩展至在线流式设置，在隐空间中采用滑动窗口因果设计 + 已解码运动特征注入，无需未来帧、无需修改扩散模型架构，即可实现实时长序列任意运动风格化。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2510.15392)

---

### 7. Causal Motion Tokenizer for Streaming Motion Generation
- **首发**：2025 年 10 月 | **ICCV 2025 Workshop (I-HFM)**
- **简介**：利用因果卷积构建 RVQ-VAE 式的 Causal Motion Tokenizer，增强长序列处理能力并确保片段间平滑过渡。配合 Masked Transformer + Residual Transformer 高效生成运动 Token，实现状态级别的流式运动合成，达到 state-of-the-art 的运动合成质量与实时生成能力。
- **链接**：
  - [论文 (CVF OpenAccess)](https://openaccess.thecvf.com/content/ICCV2025W/I-HFM/papers/Jiang_Causal_Motion_Tokenizer_for_Streaming_Motion_Generation_ICCVW_2025_paper.pdf)

---

### 8. MotionStreamer: Streaming Motion Generation via Diffusion-based Autoregressive Model in Causal Latent Space
- **首发**：2025 年 3 月 19 日，**最新**：7 Aug 2025（arXiv:2503.15451 v3）| **ICCV 2025**
- **简介**：提出 Causal Temporal AutoEncoder（Causal TAE），在因果连续隐空间上进行 AR 流式运动生成。连续隐变量避免 VQ 离散化带来的信息损失与错误累积；因果依赖建模充分利用历史运动信息实现在线解码，支持任意长度流式生成并响应在线文本 prompt 变化。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2503.15451)
  - [项目页](https://zju3dv.github.io/MotionStreamer/)
  - [代码 (GitHub)](https://github.com/zju3dv/MotionStreamer) ✅ 开源

---

### 9. DartControl (DART): A Diffusion-Based Autoregressive Motion Model for Real-Time Text-Driven Motion Control
- **首发**：2024 年 10 月 7 日，**最新**：14 Apr 2025（arXiv:2410.05260 v3）| **ICLR 2025**
- **简介**：在 Latent Diffusion 框架下联合条件化运动历史与文本，学习紧凑 Motion Primitive 空间，实现超过 300 FPS 的实时生成（RTX 4090）。支持 waypoint 目标追踪、运动插值、人-场景交互等多样化控制应用，是目前速度最快的流式骨架运动生成方法之一。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2410.05260)
  - [项目页](https://zkf1997.github.io/DART/)
  - [代码 (GitHub)](https://github.com/zkf1997/DART) ✅ 开源

---

### 10. MotionPCM: Real-Time Motion Synthesis with Phased Consistency Model
- **首发**：2025 年 1 月 31 日，**最新**：8 Mar 2025（arXiv:2501.19083 v2）
- **简介**：提出 Phased Consistency Model（PCM），分阶段对扩散过程进行一致性蒸馏，在隐空间以更少的推理步骤实现高质量实时运动合成，缓解扩散模型高计算量与实时需求之间的矛盾。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2501.19083)

---

### 11. MotionLCM: Real-time Controllable Motion Generation via Latent Consistency Model
- **首发**：2024 年 4 月 30 日，**最新**：30 Dec 2024（arXiv:2404.19759 v3）| **ECCV 2024**
- **简介**：首个将 Latent Consistency Model（LCM）引入可控人体运动生成的工作，单步/少步推理达到实时生成水平。配合 Motion ControlNet，在隐空间直接接受初始姿势等显式控制信号，实验证明在实时效率下保持出色的生成与控制能力。
- **链接**：
  - [论文 (arXiv)](https://arxiv.org/abs/2404.19759)
  - [项目页](https://dai-wenxun.github.io/MotionLCM-page/)
  - [代码 (GitHub)](https://github.com/Dai-Wenxun/MotionLCM) ✅ 开源

---

## 数据使用详情

### 数据集概览

| 数据集 | 规模 | 标注类型 | 主要用途 |
|--------|------|---------|---------|
| **HumanML3D** | 14,616 条动作 / 44,970 条文本 | 序列级文本描述 | 文本→运动生成的核心评测基准 |
| **BABEL** | AMASS 子集，帧级标注 | 帧对齐细粒度动作文本 | 流式/在线运动生成评测 |
| **KIT-ML** | 3,911 条动作 / 6,278 条文本 | 序列级文本描述 | 补充评测基准（偏步态类动作） |
| **SnapMoGen** | 20,450 条动作，4–12 秒/条 | 6 条描述/动作（含 LLM 扩增） | 表达性运动生成评测（NeurIPS 2025） |
| **100STYLE** | 100 种风格的动捕序列 | 风格标签 | 运动风格化专用基准 |
| **AMASS** | 40+ 小时动捕原始数据 | 骨骼动作（无文本） | HumanML3D / BABEL 的原始运动来源 |

---

### 各论文数据使用情况

#### 1. MotionBricks（最新 Apr 2026）
- **训练**：内部私有数据集（35 万+ 动作片段，NVIDIA 自有）；同时在 HumanML3D 等开源数据集上评测对齐
- **评测**：HumanML3D（对比基线用）、自定义生产场景（导航 + 风格 + 物体交互）
- **备注**：数据规模远超开源数据集（HumanML3D 约 1.4 万条），大规模私有数据是其极高 FPS（15,000）和低延迟（2ms）的重要基础；Smart Primitives 的评测采用自定义生产场景 Demo，而非标准学术 Benchmark。

#### 2. ActionPlan（最新 13 Mar 2026）
- **训练**：HumanML3D-272（21,466 条序列级文本-动作对）+ BABEL-272（提供帧级标注的子集）
- **评测**：HumanML3D、BABEL（流式生成）
- **备注**：BABEL 的帧级标注用于训练 per-frame action plan；部分实验在 Unitree G1 机器人上做实机验证。

#### 3. PRISM（最新 10 Mar 2026）
- **训练**：HumanML3D（因果 VAE 及 Flow Matching DiT 均在此上训练）
- **评测**：HumanML3D、MotionHub、BABEL、50 场景用户研究
- **备注**：同时在 BABEL 上评测长时程流式合成能力，MotionHub 为补充跨数据集泛化性验证。

#### 4. CMDM（最新 25 Feb 2026）
- **训练**：HumanML3D + SnapMoGen
- **评测**：HumanML3D、SnapMoGen
- **备注**：SnapMoGen 包含更长、更复杂的表达性描述（平均 48 词），用于验证模型在细粒度语义下的流式生成能力。

#### 5. FloodDiffusion（最新 6 Feb 2026）
- **训练**：HumanML3D（静态文本→运动）+ BABEL（流式场景下的帧级文本切换）
- **评测**：HumanML3D（非流式评测，FID=0.057）、BABEL（流式评测）
- **备注**：在 HumanML3D 上与非流式方法（MoMask 等）对比，在 BABEL 上与流式基线（PRIMAL、MotionStreamer 等）对比；另做 100 人用户研究（Bradley–Terry 模型）。

#### 6. LILAC（最新 17 Oct 2025）
- **训练**：100STYLE（100 种风格的动捕序列）
- **评测**：100STYLE（风格化质量与实时延迟）
- **备注**：任务为*运动风格化*而非文本→运动生成，因此不使用 HumanML3D；100STYLE 提供内容动作 + 风格参考对的评测协议。

#### 7. Causal Motion Tokenizer（Oct 2025）
- **训练**：HumanML3D
- **评测**：HumanML3D（文本→运动质量 + 实时性指标）
- **备注**：ICCV 2025 Workshop 工作，评测重点为 Tokenizer 重建质量与下游生成性能。

#### 8. MotionStreamer（最新 7 Aug 2025）
- **训练**：HumanML3D + BABEL（混合训练策略——将 BABEL 中相邻子序列配对以模拟流式场景）
- **评测**：HumanML3D（文本→运动）、BABEL（长时程流式生成）
- **备注**：发布了 272-dim HumanML3D 处理版本；TMR-based 运动评估器在 HumanML3D 上训练 100 epoch。

#### 9. DART / DartControl（最新 14 Apr 2025）
- **训练**：BABEL + HumanML3D（均基于 AMASS 原始动捕）
- **评测**：HumanML3D（文本→运动质量）、BABEL（流式控制）、自定义场景交互基准
- **备注**：BABEL 的帧级标注用于训练精细运动 Primitive；同时在 PROX、GTA-IM 等人-场景数据集上评测人-场景交互生成。

#### 10. MotionPCM（最新 8 Mar 2025）
- **训练**：HumanML3D
- **评测**：HumanML3D、KIT-ML
- **备注**：沿用 MotionLCM 的标准双数据集评测协议，验证 Phased Consistency Model 在两个基准上的生成质量与推理效率。

#### 11. MotionLCM（最新 30 Dec 2024）
- **训练**：HumanML3D（主训练集，23,384 / 1,460 / 4,380 训练/验证/测试划分）
- **评测**：HumanML3D、KIT-ML（3,911 条动作，偏步态类，4,888 / 300 / 830 划分）
- **备注**：KIT-ML 的评测结果在部分 MotionLCM 变体下缺失；控制信号（初始姿势等）来自 HumanML3D 的关节位置标注。

---

### 数据集与论文对应矩阵

| 数据集 | MotionBricks | ActionPlan | PRISM | CMDM | FloodDiff. | LILAC | CausalTok. | MotionStreamer | DART | MotionPCM | MotionLCM |
|--------|:------------:|:----------:|:-----:|:----:|:----------:|:-----:|:----------:|:-------------:|:----:|:---------:|:---------:|
| HumanML3D | ✅评测 | ✅训练+评测 | ✅训练+评测 | ✅训练+评测 | ✅训练+评测 | — | ✅训练+评测 | ✅训练+评测 | ✅训练+评测 | ✅训练+评测 | ✅训练+评测 |
| BABEL | — | ✅训练+评测 | ✅评测 | — | ✅训练+评测 | — | — | ✅训练+评测 | ✅训练+评测 | — | — |
| KIT-ML | — | — | — | — | — | — | — | — | — | ✅评测 | ✅评测 |
| SnapMoGen | — | — | — | ✅训练+评测 | — | — | — | — | — | — | — |
| 100STYLE | — | — | — | — | — | ✅训练+评测 | — | — | — | — | — |
| MotionHub | — | — | ✅评测 | — | — | — | — | — | — | — | — |
| 私有数据集 | ✅训练（35万+）| — | — | — | — | — | — | — | — | — | — |

---

## 训练数据构建

### 核心矛盾

现有数据集（HumanML3D、KIT-ML）均由**短独立片段**组成（3–10 秒，单条序列级文本描述），而流式训练需要**长序列 + 多段文本交替切换**。训练数据构建的本质是用短片段拼凑长序列，同时尽量保证过渡的物理合理性。

### 数据集层次结构

```
AMASS（原始动捕，连续长序列，无文本，40+ 小时）
  │
  ├── HumanML3D：切片 + 序列级文本标注（平均 7s，单段文本，14,616 条）
  │
  └── BABEL：保留长序列 + 帧级多段文本标注（多段文本，帧对齐）
               ← 流式训练数据的核心来源
```

BABEL 是流式训练的关键——它在 AMASS 同一段连续动捕上标注了多个时序衔接的动作文本，提供了"文本切换"的天然训练信号。

---

### 一个长训练样本的具体构成

以 30fps、HumanML3D 263 维表示为例：

```
长样本（T = 240 帧，共 8 秒）

帧索引:   1          60         120        180        240
          │           │           │           │           │
运动:   ══════════╪═══════════╪═══════════╪═══════════╣
                walking     turning     jogging     stopping

文本标注（逐帧）：
  frame   1– 60:  c₁ = "a person walks forward slowly"
  frame  61–120:  c₂ = "a person turns to the left"
  frame 121–180:  c₃ = "a person starts jogging"
  frame 181–240:  c₄ = "the person slows down and stops"

运动帧 x_t ∈ ℝ^{263}，每帧包含：
  - 22 关节局部旋转（6D rotation）+ 速度
  - 根节点全局轨迹（方向 + 高度）
  - 脚部接触标签（4 dim）

训练目标：
  给定 x_{1:t-1} 和 c_{k(t)}，预测 x_t
  文本在 t = 61, 121, 181 时切换
```

---

### 三种主要构建策略

#### 策略 1：直接使用 BABEL 长序列（最自然）

BABEL 长序列本身是连续动捕，直接在上面加帧级文本标签即可使用，过渡天然、无拼接伪影。

**重叠标注的处理**（BABEL 中同一帧可能有多个动作标签，如"walking"和"waving"同时发生）：

| 处理方式 | 说明 | 适用场景 |
|---------|------|---------|
| 取主标签 | 选优先级更高的动作 | 简单实现 |
| 拼接文本 | "walking and waving" | 多动作描述 |
| 丢弃重叠帧 | 只保留单一主动作段 | 标注干净优先 |

#### 策略 2：拼接 HumanML3D 相邻片段（MotionStreamer 的做法）

从 HumanML3D 中找来自**同一 AMASS 原始动捕、时间上相邻**的片段，拼接成长序列：

```
原始 AMASS 长序列:
  ───────────────────────────────────────────────────────

HumanML3D 切出的相邻片段（来自同一 AMASS clip）:
  [clip A: 帧 0– 80, "walking"] [clip B: 帧 70–150, "turning"]

拼接（以 clip B 的起点对齐 clip A 的终点）:
  [walking 80 帧] → [turning 80 帧] → 160 帧长样本，2 段文本
```

关键：必须保证两段片段来自**同一 AMASS 序列且时间连续**，否则拼接处姿势跳变（脚悬空、身体抖动）。BABEL 的帧级标注可以指示哪些 HumanML3D 片段在原始序列中相邻。

#### 策略 3：随机拼接 + 过渡平滑（数据量最大，质量最低）

随机采样 2–4 段 HumanML3D 片段强行拼接，拼接处做平滑处理：

| 平滑方法 | 说明 |
|---------|------|
| 线性插值过渡帧 | 在拼接处插入 5–10 帧线性插值，平滑过渡 |
| 姿势相似度筛选 | 只拼接起止姿势相似的片段（通过关节位置距离阈值过滤） |
| IK 修正 | 用逆运动学修正根节点位置，消除跳变 |

通常作为**预训练阶段**的数据增强，后期用策略 1/2 精调。

---

### 训练时的关键设计决策

#### 1. 窗口采样

长样本不整段送入模型，而是随机裁出固定长度的滑动窗口以支持 batch 训练：

```
长样本 T = 600 帧
训练时随机裁出窗口（W = 120 帧）:
  窗口 [60:180]、[200:320]、[450:570] ...

每个窗口内保留对应的帧级文本标签：
  若文本切换发生在窗口内，窗口两段分别用不同文本条件
```

#### 2. 因果性保证

窗口内 attention 严格下三角，frame t 只能 attend {1…t-1}：

- AR 类方法：显式因果 mask
- Diffusion Forcing：下三角噪声调度（历史帧低噪声 → 未来帧高噪声），用噪声结构隐式实现因果性，无需因果 mask

#### 3. Exposure Bias（训练-推理差距）

训练用**真实历史帧**（teacher forcing），推理用**自己生成的帧**（可能有误差积累）。

| 缓解方法 | 说明 |
|---------|------|
| Scheduled Sampling | 以概率 p 将历史帧换成上一步预测帧，p 随训练进度提升 |
| DAgger 式数据增强 | 推理跑一段，把生成帧存下来混入训练数据 |
| 历史帧噪声注入 | 训练时给历史帧加少量高斯噪声，提升对不完美历史的鲁棒性 |

---

### 各范式对数据格式的具体要求

| 范式 | 训练样本格式 | 特殊要求 |
|------|------------|---------|
| AR + Diffusion Head (MotionStreamer) | `(z_{1:L}, c_{k(l)})` 因果隐序列 | 需先用 Causal TAE 将运动编码为隐向量，L = T/s（s 为下采样率） |
| Diffusion Forcing (FloodDiffusion) | `(x_{1:T}, {c_t}, {s_t})` 含逐帧噪声级 | 需在线采样下三角噪声调度 {s_t}；BABEL 帧级标注直接用于 {c_t} |
| 一致性蒸馏 (MotionLCM) | `(x_{1:T}, c)` 短序列为主 | 流式靠 ControlNet 的初始姿势条件衔接；训练数据可以是短片段，无需多段文本 |
| Action Planning (ActionPlan) | `(x_{1:T}, {c_t}, {a_t})` 含逐帧 action plan | 需额外构建 `a_t = CLIP_text(c_{k(t)})`；BABEL 帧级标注决定每帧属于哪段文本 |
| Motion Primitive AR (DART) | `(z_{1:L}, c_{k(l)})` MP 隐序列 | L ≪ T（每个 MP 约 8 帧）；BABEL 帧级标注用于切割 MP 边界 |

---

### 混合训练策略（实际工程）

```
阶段 1：离线预训练（重点学文本-运动对应）
  数据: HumanML3D（短片段，文本质量高）
  目标: 建立基础的文本→运动生成能力

阶段 2：流式微调（重点学文本切换和长时程稳定性）
  数据: BABEL 长序列（帧级标注，自然过渡）
        + 拼接 HumanML3D 相邻片段（扩充数量）
  目标: 在线文本切换响应 + 长序列不漂移

数据比例（经验值，各工作有所不同）:
  HumanML3D : BABEL ≈ 3:1 ~ 5:1
  （HumanML3D 文本质量更高，BABEL 提供流式信号）
```

**理想长训练样本**：来自 AMASS 的连续动捕片段（30–600 帧），附 BABEL 帧级文本标签，包含 2–6 次文本切换，每次切换处动作物理上自然衔接。
