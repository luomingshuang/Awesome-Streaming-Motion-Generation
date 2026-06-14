# FloodDiffusion 论文详细解读

> **论文**：FloodDiffusion: Tailored Diffusion Forcing for Streaming Motion Generation  
> **时间**：首发 2024.12.03，最新 v2（2026.02.06）| **CVPR 2026**  
> **链接**：[arXiv](https://arxiv.org/abs/2512.03520) · [项目页](https://shandaai.github.io/FloodDiffusion/) · [代码](https://github.com/ShandaAI/FloodDiffusion) · [模型](https://huggingface.co/ShandaAI/FloodDiffusion)

---

## 目录

1. [动机与问题设定](#1-动机与问题设定)
2. [现有方法的局限](#2-现有方法的局限)
3. [核心思路：从 Diffusion Forcing 出发](#3-核心思路从-diffusion-forcing-出发)
4. [三个关键改动](#4-三个关键改动)
5. [数学形式化](#5-数学形式化)
6. [网络架构](#6-网络架构)
7. [训练细节](#7-训练细节)
8. [流式推理算法](#8-流式推理算法)
9. [实验结果](#9-实验结果)
10. [消融实验](#10-消融实验)
11. [局限与未来方向](#11-局限与未来方向)
12. [与其他方法的对比总结](#12-与其他方法的对比总结)

---

## 1. 动机与问题设定

### 任务目标

![Figure 1: FloodDiffusion teaser — 给定时变文本（"raise knees" → "squats"），生成平滑连续的人体运动](https://arxiv.org/html/2512.03520v2/x1.png)

给定**随时间动态变化的文本提示序列**，以**实时、在线**的方式生成与文本语义对齐、在切换处平滑过渡的人体骨骼运动流：

```
输入:  "walk forward" → "raise knees" → "do squats" → "stand still" → ...
           t=0               t=60              t=120             t=200

输出:  frame_1 → frame_2 → ... → frame_N → ...  （持续、实时、无限长）
```

### 应用场景

- 游戏 NPC 实时响应玩家语音指令
- 人形机器人持续运动控制
- 虚拟 Avatar 实时驱动
- VR/AR 沉浸式交互

### 核心约束

1. **因果性**：生成 $x_t$ 时不能访问 $t$ 之后的任何帧或文本
2. **低延迟**：每帧生成延迟足够小，目标 ≥ 20 FPS
3. **无限长度**：序列长度没有上界，不因变长而退化

---

## 2. 现有方法的局限

FloodDiffusion 在引言中对现有流式运动生成方法进行了批判性分析：

| 方法类型 | 代表工作 | 核心问题 |
|---------|---------|---------|
| **非流式方法** | MoMask、MDM | 需要完整文本，无法处理持续变化的 prompt |
| **分块扩散（Chunk-based）** | PRIMAL | 首块延迟高（需等整块生成完才能输出第一帧） |
| **AR + 扩散头** | MotionStreamer | 历史利用受 KV Cache 容量限制；跨块误差积累 |

```
分块方法的延迟问题：

  生成第 1 块（帧 1–30）：需等待整块去噪完成 → 延迟 = 完整扩散时间
  ┌───────────────────────┐
  │  去噪步骤 1..T        │ → 输出帧 1~30（等了 T 步才出第一帧）
  └───────────────────────┘

FloodDiffusion 的目标：每步输出 1 帧，首帧延迟 ≈ 1 步
```

---

## 3. 核心思路：从 Diffusion Forcing 出发

FloodDiffusion 的出发点是 **Diffusion Forcing**（Black et al., 2024）——一个为时序生成设计的框架。

### Diffusion Forcing 的基本思想

对序列中每一帧**独立**分配噪声时间步（而非所有帧共享同一时间步），允许不同帧处于不同的"去噪程度"：

```
标准扩散（所有帧同一时间步）：
  x₁^(t)  x₂^(t)  x₃^(t)  x₄^(t)  x₅^(t)   ← 同一噪声级 t
   ↕ 同步去噪

Diffusion Forcing（每帧独立时间步）：
  x₁^(t₁) x₂^(t₂) x₃^(t₃) x₄^(t₄) x₅^(t₅)  ← 不同噪声级
   ↕ 独立去噪
```

这使得模型可以**以已去噪的历史帧为条件**，预测仍处于高噪声状态的未来帧，天然支持流式生成。

### 为什么直接用 Diffusion Forcing 不够？

原始 Diffusion Forcing 用于视频生成，直接迁移到运动生成有三个问题：

1. **因果注意力损害质量**：视频版本用因果 Attention，但运动帧的局部窗口内信息双向都有用，强制因果掩码导致 FID 从 0.057 暴增到 3.377（消融实验数据）
2. **随机噪声调度不收敛**：原版对每帧随机采样时间步，缺乏结构性，导致流式局部性定理无法成立，FID = 3.883
3. **文本条件注入粗糙**：原版用全局文本条件，无法响应帧级文本切换

FloodDiffusion 针对这三点各提出一个改动。

---

## 4. 三个关键改动

### 改动 1：双向注意力（Bi-directional Attention）

**做什么**：在去噪 Transformer 中，将因果掩码替换为**双向（全）注意力**。

**为什么**：在 Diffusion Forcing 框架下，时刻 $t$ 的"有效上下文"是区间 $[0, n(t))$（已激活的帧），这个范围内的信息双向都合法。强制因果掩码会丢弃窗口内未来方向的有效信息。

```
因果掩码 vs 双向注意力（窗口内 5 帧示例）：

因果掩码：
       x₁  x₂  x₃  x₄  x₅
  x₁ [ ✓   ✗   ✗   ✗   ✗ ]
  x₂ [ ✓   ✓   ✗   ✗   ✗ ]
  x₃ [ ✓   ✓   ✓   ✗   ✗ ]   ← 丢弃了窗口内后续帧的信息
  x₄ [ ✓   ✓   ✓   ✓   ✗ ]
  x₅ [ ✓   ✓   ✓   ✓   ✓ ]

双向注意力（FloodDiffusion）：
       x₁  x₂  x₃  x₄  x₅
  x₁ [ ✓   ✓   ✓   ✓   ✓ ]
  x₂ [ ✓   ✓   ✓   ✓   ✓ ]
  x₃ [ ✓   ✓   ✓   ✓   ✓ ]   ← 窗口内全局感知，更充分
  x₄ [ ✓   ✓   ✓   ✓   ✓ ]
  x₅ [ ✓   ✓   ✓   ✓   ✓ ]

注意：双向只在激活窗口 [0, n(t)) 内，窗口外的未来帧不参与计算。
```

**效果**（消融）：因果 Attention → FID = 3.377；双向 Attention → FID = 0.057，提升 60 倍。

---

### 改动 2：下三角时间调度器（Lower-Triangular Timestep Scheduler）

**做什么**：用一个**确定性的、结构化的**噪声时间步调度替换原版的随机采样。

**定义**：对第 $k$ 帧，在全局去噪步骤 $t \in [0, 1]$ 时，其噪声参数为：

$$\alpha^k_t = \text{clamp}(t - k/n_s,\ 0,\ 1), \quad \beta^k_t = 1 - \alpha^k_t$$

其中 $n_s$ 是流式步长（streaming step size），论文取 $n_s = 5$。

**直觉**：这形成了一个"瀑布式激活"模式——与 Diffusion Forcing 随机调度和 Chunk 扩散的对比见下图：

![Figure 3: 三种噪声调度对比 — 随机调度（窗口不确定）/ Chunk 扩散（块内均匀）/ 本文下三角调度（每帧匀速推进）](https://arxiv.org/html/2512.03520v2/x3.png)

```
t（全局去噪进度，从 0 到 1）→

帧索引 k：  0    1    2    3    4    5    6    7 ...
            ─────────────────────────────────────────
  t=0.0  α: 0    0    0    0    0    0    0    0   ← 所有帧纯噪声
  t=0.2  α: 1    0    0    0    0    0    0    0   ← 帧0已去噪
  t=0.4  α: 1    1    0    0    0    0    0    0   ← 帧1已去噪
  t=0.6  α: 1    1    1    0    0    0    0    0   ← 帧2已去噪
  t=0.8  α: 1    1    1    1    0    0    0    0   ← 帧3已去噪
  t=1.0  α: 1    1    1    1    1    0    0    0   ← 帧4已去噪

α^k_t = 1 → 帧 k 已完全去噪（clean，输出区）
α^k_t = 0 → 帧 k 仍是纯噪声（not yet activated，等待区）
0<α^k_t<1  → 帧 k 正在去噪（活跃窗口）
```

**关键性质（硬饱和）**：$\alpha^k_t \in \{0, 1\}$ 在窗口外严格饱和——超过 $n(t) = \lceil t \cdot n_s \rceil$ 的帧是确定性纯噪声，低于 $m(t)$ 的帧是确定性干净帧，两者都不需要计算速度场。这保证了**流式局部性定理**成立。

**效果**（消融）：随机调度 → FID = 3.883；下三角调度 → FID = 0.057。

---

### 改动 3：连续帧级文本条件注入（Continuous Text Conditioning）

**做什么**：将文本条件从**全局单一**改为**逐帧连续**注入。

**具体**：用 T5 文本编码器对每帧当前有效的文本 $c_{k(t)}$ 编码，通过旋转位置编码注入 DiT，并用 Attention Mask 阻止 motion token attend 到不对应时间段的文本 token：

```
标准做法（全局文本）：
  "walk forward" → CLIP → 单一向量 e
  整段序列所有帧共用同一个 e 作为条件

FloodDiffusion（逐帧文本）：
  帧  1~60:  "walk forward" → T5 → e₁
  帧 61~120: "raise knees"  → T5 → e₂
  帧 121~200: "do squats"   → T5 → e₃

  每帧 x_t 的 Attention 只能 attend 到对应时间段的文本 e_{k(t)}
  （Attention Mask 阻止跨段）

  文本切换时：
    t=60→61 时，e 从 e₁ 切换为 e₂
    下一步去噪即以 e₂ 为条件，响应延迟 = 0（当前步）
```

---

## 5. 数学形式化

### 5.1 向量化时间调度（Vectorized Time Schedule）

标准扩散用标量时间步 $t$ 对所有帧加噪：
$$p_t(x|z) = \mathcal{N}(x;\ \alpha_t z,\ \beta_t^2 I)$$

FloodDiffusion 推广为向量化版本，每帧独立加噪：
$$p_t(x|z) = \prod_k \mathcal{N}(x^k;\ \alpha^k_t z^k,\ (\beta^k_t)^2 I)$$

每帧的条件路径独立，互不干扰。

### 5.2 流式局部性定理（Theorem 3.8）

在下三角调度下，去噪速度场满足局部性：

$$u_t(X_t, c^{0:K}) = \left[0^{0:m(t)},\ u^{m(t):n(t)}_t(\cdots),\ 0^{n(t):K}\right]$$

其中：
- $m(t) = \lceil (t-1) \cdot n_s \rceil$：已完全去噪的帧的截止索引（输出区）
- $n(t) = \lceil t \cdot n_s \rceil$：当前激活的最大帧索引（活跃区右边界）

**含义**：
- 已去噪帧（$k < m(t)$）：速度场为 0，固定不动，可直接输出
- 纯噪声帧（$k \geq n(t)$）：速度场为 0，无需计算，等待后续激活
- 只有**活跃窗口** $[m(t), n(t))$ 内的帧参与当前步的去噪计算

**推论**：
- 每步最多输出 1 帧 → 首帧延迟 = 1 个全局去噪步骤
- 文本切换的响应延迟上界 = $n_s$ 帧（= 5 帧，约 0.25s @ 20FPS）

### 5.3 训练目标（Flow Matching）

与标准 Diffusion Forcing 用 ELBO 近似不同，FloodDiffusion 使用 **Flow Matching** 的速度匹配目标：

$$\hat{u}_t = \arg\min \mathbb{E}_{t,z,\epsilon} \left\| u^\theta_t(x_t, c) - u_t(x_t|z) \right\|^2$$

其中真实速度场 $u_t(x_t|z) = z - \epsilon$（线性插值路径，从噪声指向数据）。

**优势**：不依赖 ELBO 近似，在下三角调度下保证**精确似然**，无近似误差。

---

## 6. 网络架构

FloodDiffusion 由两个模块串联：**Causal VAE** 压缩运动到隐空间，**DiT 骨干**在隐空间做流式去噪。

![Figure 2: FloodDiffusion Pipeline Overview — 263D 运动流经 Causal VAE 编码到 4D 隐序列，DiT 在活跃窗口 m(t):n(t) 预测速度场，推理时从噪声出发滑动窗口逐帧解码输出](https://arxiv.org/html/2512.03520v2/x2.png)

### 6.1 Causal VAE

```
原始运动: x ∈ ℝ^{T×263}
    ↓ Causal Encoder（因果卷积，编码第 l 帧时不访问第 l+1 帧之后）
隐向量:   z ∈ ℝ^{T/4 × 4}    （时间下采样 4×，隐通道 4 维）
    ↓ Decoder
重建运动: x̂ ∈ ℝ^{T×263}
```

- 基于 Wan2.1 架构改造为 1D 运动（原版处理视频，这里处理骨骼序列）
- 编码器和解码器均为**严格因果**：$z_l$ 只依赖 $x_{1:4l}$，不访问未来帧
- 训练损失：$\mathcal{L}_\text{VAE} = \|x - \hat{x}\|^2 + \lambda \cdot \mathcal{L}_\text{commitment}$

**消融（Table 4）对比不同 VAE**：

| VAE 类型 | FID ↓ |
|---------|------:|
| VQ-VAE | 0.1259 |
| MotionStreamer CausalVAE | 0.0271 |
| **Wan CausalVAE（本文选用）** | **0.0290** |

选 Wan CausalVAE 的原因：工程成熟度高，与 DiT 骨干适配好，性能与 MotionStreamer VAE 相当。

### 6.2 DiT 骨干（Diffusion Transformer）

```
输入：
  - 带噪隐向量 {z^k_{t_k}}    ← 每帧独立噪声级
  - 噪声级序列 {t_k}          ← 通过共享时间嵌入层注入
  - 逐帧文本特征 {T5(c_{k(t)})} ← 通过 RoPE 旋转位置编码注入

处理：
  - 双向 Self-Attention（活跃窗口 [0, n(t)) 内全局）
  - Attention Mask：阻止 motion token attend 到不对应时间段的文本 token
  - 共享时间步嵌入路径（所有帧共用同一套参数）

输出：
  - 预测速度场 u^θ_t（每帧的去噪方向）
```

---

## 7. 训练细节

### Causal VAE 训练

| 超参 | 值 |
|-----|----|
| 优化器 | AdamW，lr = 2×10⁻⁴ |
| 训练步数 | 300K steps |
| 预热步数 | 1000 steps |
| 损失 | ℓ₂ 重建 + commitment loss |

### DiT 扩散模型训练

| 超参 | 值 |
|-----|----|
| 优化器 | AdamW，lr = 1×10⁻³ |
| 学习率调度 | 余弦退火，$T_{max} = 1000$ |
| 训练步数 | 50K steps |
| 流式步长 $n_s$ | 5 |
| CFG scale | 6 |

### 训练数据

- **HumanML3D**：14,616 条运动 / 44,970 条文本（序列级）→ 建立文本-运动基础对齐
- **BABEL**：AMASS 的帧级标注子集 → 提供文本切换的流式训练信号

混合策略：HumanML3D 文本质量高用于离线预训练，BABEL 帧级标注用于流式微调。

---

## 8. 流式推理算法

```
Algorithm: FloodDiffusion Streaming Inference

初始化：
  X₀ ~ N(0, I)^{K×d}    ← 从纯噪声出发
  t ← 0

循环（每步 Δt = 1/N_steps）：

  1. 计算活跃窗口边界：
       m(t) = ⌈(t-1) · n_s⌉    ← 已输出帧的右边界
       n(t) = ⌈ t    · n_s⌉    ← 当前激活帧的右边界

  2. 读取活跃窗口对应的文本条件 c_{k(t)}
     （若已发生文本切换，直接使用新文本，无需任何额外处理）

  3. 只对活跃帧 [m(t), n(t)) 运行去噪（Euler 步）：
       u = DiT( X_t[m:n], {t_k}[m:n], T5(c) )
       X_{t+Δt}[m:n] = X_t[m:n] + u · Δt
     （窗口外的帧不参与计算，速度场为 0）

  4. 若 m(t+Δt) > m(t)，新增帧已完全去噪：
       z_new = X_{t+Δt}[m(t)]
       x_new = CausalVAE.decode(z_new)    ← 解码到运动帧
       输出 x_new 给下游（渲染/机器人控制/Avatar 驱动）

  t ← t + Δt
```

**关键性质**：
- 每次 Transformer 前向只处理 $n_s = 5$ 帧，计算量与序列总长度无关（$O(1)$）
- 文本切换后，下一步去噪即以新文本为条件，响应延迟 ≤ $n_s$ 帧
- 已输出帧永久固定，无需维护 KV Cache 或历史 Buffer

---

## 9. 实验结果

### 9.1 定量结果（HumanML3D，Table 1）

**时变文本条件对比（Figure 4）**：相同文本在不同帧时机输入时产生不同运动，验证了逐帧文本条件的有效性。

![Figure 4: 时变文本条件对比 — 左上：分帧输入；右上：同时输入；左下：两段文本提前输入；右下：两段文本延迟输入](https://arxiv.org/html/2512.03520v2/x4.png)

**长序列生成（Figure 5）**：左图展示无新 prompt 时模型持续重复当前动作；右图展示用"stand"指令主动终止运动。

![Figure 5: 长序列生成对比 — 无新 prompt 时重复（左）vs 语言指令终止（右）](https://arxiv.org/html/2512.03520v2/x5.png)

| 方法 | 流式 | FID ↓ | R@3 ↑ | MM-Dist ↓ | 抖动(PJ) ↓ | AUJ ↓ |
|------|:----:|------:|------:|----------:|----------:|------:|
| 真实运动 | — | 0.002 | 0.797 | 2.974 | 0.541 | 11.70 |
| MoMask（非流式 SOTA） | ✗ | **0.045** | 0.807 | 2.958 | — | — |
| MotionStreamer | ✅ | 0.092 | 0.802 | 2.909 | 0.912 | 16.57 |
| PRIMAL | ✅ | 0.511 | 0.780 | 3.120 | 1.304 | 19.36 |
| **FloodDiffusion** | ✅ | **0.057** | **0.810** | **2.887** | **0.713** | **14.05** |

**解读**：
- FID 0.057 与非流式 SOTA MoMask（0.045）差距极小（仅 0.012），是**第一个追平非流式方法的流式方法**
- R@3 和 MM-Dist 全面超越所有基线（含非流式方法）
- 流式专项指标大幅领先：PJ（抖动）比 MotionStreamer 低 22%，AUJ 低 15%

### 9.2 主观用户研究（Table 2，Bradley-Terry 系数）

100 名参与者，两两对比，系数越高越被偏好：

| 方法 | 总体偏好 | 过渡流畅度 | 一致性 |
|------|--------:|----------:|------:|
| 真实运动 | +0.224 | +0.299 | +0.280 |
| **FloodDiffusion** | **+0.024** | **+0.152** | **-0.021** |
| MotionStreamer | -0.338 | -0.136 | -0.055 |
| PRIMAL | -0.599 | -0.315 | -0.203 |

FloodDiffusion 在所有生成方法中得分最高，**过渡流畅度尤为突出**（+0.152，是 MotionStreamer 的绝对优势 0.288 个点）。

### 9.3 速度

- 推理速度约 **50 FPS**，满足实时要求（≥ 20 FPS）
- 另提供 Tiny 版本，适合更严苛的低延迟部署场景

---

## 10. 消融实验

### 10.1 双向注意力 vs 因果注意力（Table 3）

| 注意力类型 | FID ↓ |
|-----------|------:|
| **双向（本文）** | **0.057** |
| 因果掩码 | 3.377 |

差距 60 倍。因果掩码丢弃了活跃窗口内合法的"前瞻"信息，质量崩溃。**双向注意力是 FloodDiffusion 能工作的必要条件。**

### 10.2 下三角调度 vs 随机调度（Table 3）

| 调度类型 | FID ↓ |
|---------|------:|
| **下三角（本文）** | **0.057** |
| 随机采样（原版 Diffusion Forcing） | 3.883 |

差距 68 倍。随机调度缺乏"硬饱和"结构，流式局部性定理不成立，模型无法学到有效的因果流式生成。**下三角调度是理论保证的基础。**

### 10.3 CFG 尺度（Figure 6）

![Figure 6: CFG scale 对 FID 和 MM-Dist 的影响 — CFG=6 时达到最优（FID=0.057，MM-Dist=2.852）](https://arxiv.org/html/2512.03520v2/sec/pics/output.png)

| CFG scale | FID ↓ |
|-----------|------:|
| 1（无 CFG） | ~0.30 |
| 3 | ~0.12 |
| **6（本文）** | **0.057** |
| 9 | 略微上升 |

最优 CFG scale = 6。

---

## 11. 局限与未来方向

### 局限

1. **无语义记忆**：无法处理"重复上一个动作"类指令。历史帧输出后固定，不维护语义摘要。
   - 提出方向：接入辅助 LLM 解释高层语义意图

2. **长期风格一致性未充分验证**：极长序列（数百秒）的风格漂移未被评测。
   - 提出方向：引入游戏/视频的伪标注运动数据扩充训练集

3. **缺乏风格多样性控制**：假设整段序列风格统一，不支持细粒度风格切换。

### 未来方向

- 多模态条件（音频、力反馈、环境感知）驱动流式运动生成
- 接入显式语义理解模块处理高层抽象指令
- 与人形机器人控制框架对接（类似 ActionPlan 的实机部署）

---

## 12. 与其他方法的对比总结

| 维度 | FloodDiffusion | MotionStreamer | DART | ActionPlan |
|------|:--------------:|:-------------:|:----:|:----------:|
| **生成框架** | Diffusion Forcing | AR + 扩散头 | LDM + MP | AR + 扩散 |
| **注意力** | 双向（窗口内） | 因果 | 因果 | 因果 |
| **因果机制** | 下三角噪声调度 | 因果掩码 | 因果掩码 | 因果掩码 |
| **历史管理** | 已输出帧固定，无需 Cache | KV Cache | MP Buffer | KV Cache |
| **文本粒度** | 逐帧 | 块级 | Primitive 级 | 逐帧（Action Plan） |
| **FID（HumanML3D）** | **0.057** | 0.092 | — | — |
| **推理速度** | ~50 FPS | 实时 | >300 FPS | 实时 |
| **有理论保证** | ✅（局部性定理） | — | — | — |
| **开源** | ✅ | ✅ | ✅ | ✅ |

### FloodDiffusion 最独特的四点

1. **不需要 KV Cache**：历史帧固定后退出计算，内存开销恒定（$O(n_s)$），实现最简洁
2. **统一框架**：去噪、流式生成、文本切换全在 Flow Matching 框架内解决，无需额外 AR 模块
3. **数学保证**：流式局部性定理给出首帧延迟和文本响应延迟的严格上界（$n_s$ 帧），不依赖启发式设计
4. **质量最优**：在所有流式方法中 FID 最低，与非流式 SOTA 差距极小（0.057 vs 0.045）

---

## 13. 项目页演示视频

> 视频来源：[https://shandaai.github.io/FloodDiffusion/](https://shandaai.github.io/FloodDiffusion/)  
> 在 VS Code / 支持 HTML 的 Markdown 渲染器中可直接播放；GitHub 上点击链接跳转观看。

### 主演示

<video width="100%" controls>
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/test_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/test_captioned.mp4">▶ 主演示视频</a>
</video>

---

### 野外文本 Prompt 结果（Results with in-the-wild text prompts）

<video width="48%" controls style="display:inline-block;margin-right:2%">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/crawl_forward_5_stand_up_3_walk_4_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/crawl_forward_5_stand_up_3_walk_4_captioned.mp4">▶ crawl forward → stand up → walk</a>
</video>
<video width="48%" controls style="display:inline-block">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/punch_forward_3_dodge_3_kick_3_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/punch_forward_3_dodge_3_kick_3_captioned.mp4">▶ punch forward → dodge → kick</a>
</video>

<video width="48%" controls style="display:inline-block;margin-right:2%">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/breakdance_6_freeze_3_stand_up_4_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/breakdance_6_freeze_3_stand_up_4_captioned.mp4">▶ breakdance → freeze → stand up</a>
</video>
<video width="48%" controls style="display:inline-block">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/walk_in_circle_6_sit_down_2_stand_up_4_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/walk_in_circle_6_sit_down_2_stand_up_4_captioned.mp4">▶ walk in circle → sit down → stand up</a>
</video>

<video width="48%" controls style="display:inline-block">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/block_attack_3_counter_punch_3_step_back_3_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/block_attack_3_counter_punch_3_step_back_3_captioned.mp4">▶ block attack → counter punch → step back</a>
</video>

---

### 相同文本、不同输入时机（Same text prompt, different input timesteps）

<video width="23%" controls style="display:inline-block;margin-right:1%">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/video_1_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/video_1_captioned.mp4">▶ variant 1</a>
</video>
<video width="23%" controls style="display:inline-block;margin-right:1%">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/video_2_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/video_2_captioned.mp4">▶ variant 2</a>
</video>
<video width="23%" controls style="display:inline-block;margin-right:1%">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/video_3_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/video_3_captioned.mp4">▶ variant 3</a>
</video>
<video width="23%" controls style="display:inline-block">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/video_4_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/video_4_captioned.mp4">▶ variant 4</a>
</video>

---

### 语言指令终止运动（Stop by neural language command）

<video width="48%" controls style="display:inline-block;margin-right:2%">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/video_5_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/video_5_captioned.mp4">▶ stop example 1</a>
</video>
<video width="48%" controls style="display:inline-block">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/video_6_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/video_6_captioned.mp4">▶ stop example 2</a>
</video>

---

### 与非流式方法对比（vs MoMask）

<video width="48%" controls style="display:inline-block;margin-right:2%">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/walk_while_bent_over_4_walk_backwards_5_baseline_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/walk_while_bent_over_4_walk_backwards_5_baseline_captioned.mp4">▶ MoMask（baseline）— walk bent over → walk backwards</a>
</video>
<video width="48%" controls style="display:inline-block">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/walk_while_bent_over_4_walk_backwards_5_ours_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/walk_while_bent_over_4_walk_backwards_5_ours_captioned.mp4">▶ FloodDiffusion（ours）— walk bent over → walk backwards</a>
</video>

<video width="48%" controls style="display:inline-block;margin-right:2%">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/go_upstairs_4_decending_stairs_4_baseline_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/go_upstairs_4_decending_stairs_4_baseline_captioned.mp4">▶ MoMask（baseline）— go upstairs → descending stairs</a>
</video>
<video width="48%" controls style="display:inline-block">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/go_upstairs_4_decending_stairs_4_ours_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/go_upstairs_4_decending_stairs_4_ours_captioned.mp4">▶ FloodDiffusion（ours）— go upstairs → descending stairs</a>
</video>

---

### 与其他流式方法对比（vs PRIMAL & MotionStreamer）

**stumble → regain balance → walk on：**

<video width="31%" controls style="display:inline-block;margin-right:1%">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/compare/stumble_3_regain_a_balance_3_walk_on_4_1_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/compare/stumble_3_regain_a_balance_3_walk_on_4_1_captioned.mp4">▶ PRIMAL</a>
</video>
<video width="31%" controls style="display:inline-block;margin-right:1%">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/compare/stumble_3_regain_a_balance_3_walk_on_4_2_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/compare/stumble_3_regain_a_balance_3_walk_on_4_2_captioned.mp4">▶ MotionStreamer</a>
</video>
<video width="31%" controls style="display:inline-block">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/compare/stumble_3_regain_a_balance_3_walk_on_4_3_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/compare/stumble_3_regain_a_balance_3_walk_on_4_3_captioned.mp4">▶ FloodDiffusion</a>
</video>

**jump for joy → land → clap hands：**

<video width="31%" controls style="display:inline-block;margin-right:1%">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/compare/jump_for_joy_3_land_3_clap_hands_3_1_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/compare/jump_for_joy_3_land_3_clap_hands_3_1_captioned.mp4">▶ PRIMAL</a>
</video>
<video width="31%" controls style="display:inline-block;margin-right:1%">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/compare/jump_for_joy_3_land_3_clap_hands_3_2_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/compare/jump_for_joy_3_land_3_clap_hands_3_2_captioned.mp4">▶ MotionStreamer</a>
</video>
<video width="31%" controls style="display:inline-block">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/compare/jump_for_joy_3_land_3_clap_hands_3_3_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/compare/jump_for_joy_3_land_3_clap_hands_3_3_captioned.mp4">▶ FloodDiffusion</a>
</video>

---

### 消融实验对比（Ablation：Random / Causal / Ours）

**act like sneaking through a laser grid：**

<video width="31%" controls style="display:inline-block;margin-right:1%">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/random/act_like_sneaking_carefully_through_a_laser_grid_10_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/random/act_like_sneaking_carefully_through_a_laser_grid_10_captioned.mp4">▶ Random Schedule（崩溃）</a>
</video>
<video width="31%" controls style="display:inline-block;margin-right:1%">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/causal/act_like_sneaking_carefully_through_a_laser_grid_10_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/causal/act_like_sneaking_carefully_through_a_laser_grid_10_captioned.mp4">▶ Causal Attention（质量差）</a>
</video>
<video width="31%" controls style="display:inline-block">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/ours/act_like_sneaking_carefully_through_a_laser_grid_10_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/ours/act_like_sneaking_carefully_through_a_laser_grid_10_captioned.mp4">▶ FloodDiffusion（最优）</a>
</video>

**turn around：**

<video width="31%" controls style="display:inline-block;margin-right:1%">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/random/turn_around_3_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/random/turn_around_3_captioned.mp4">▶ Random Schedule</a>
</video>
<video width="31%" controls style="display:inline-block;margin-right:1%">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/causal/turn_around_3_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/causal/turn_around_3_captioned.mp4">▶ Causal Attention</a>
</video>
<video width="31%" controls style="display:inline-block">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/ours/turn_around_3_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/ours/turn_around_3_captioned.mp4">▶ FloodDiffusion</a>
</video>

**move like a zombie：**

<video width="31%" controls style="display:inline-block;margin-right:1%">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/random/move_like_a_zombie_walking_slowly_and_stumbling_10_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/random/move_like_a_zombie_walking_slowly_and_stumbling_10_captioned.mp4">▶ Random Schedule</a>
</video>
<video width="31%" controls style="display:inline-block;margin-right:1%">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/causal/move_like_a_zombie_walking_slowly_and_stumbling_10_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/causal/move_like_a_zombie_walking_slowly_and_stumbling_10_captioned.mp4">▶ Causal Attention</a>
</video>
<video width="31%" controls style="display:inline-block">
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/ours/move_like_a_zombie_walking_slowly_and_stumbling_10_captioned.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/ours/move_like_a_zombie_walking_slowly_and_stumbling_10_captioned.mp4">▶ FloodDiffusion</a>
</video>

---

### 实时 Demo

<video width="100%" controls>
  <source src="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/real-time demo.mp4" type="video/mp4">
  <a href="https://shandaai.github.io/FloodDiffusion/static/video_streaming_res/real-time demo.mp4">▶ Real-time Demo</a>
</video>
