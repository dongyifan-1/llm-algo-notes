---
title: 第 2 课 · Transformer 与注意力机制
tags:
  - 大模型基础
  - Transformer
  - 注意力
status: ✅
created: 2026-12-25
review: 2026-12-26
---

# 第 2 课 · Transformer 与注意力机制

**配套教材**　[第 2 章 分词与嵌入](../教材/ch02.md) · [第 4 章 注意力](../教材/ch04.md) · [第 5 章 多头变体](../教材/ch05.md) · [全书目录](../00-导航/学习路线.md)

> 一句话：自注意力就是一个可学习的、带权重的“查字典”；现代 LLM = Decoder-Only Transformer + 一堆小改进。
> 对应资料：LLM-RL-Visualized 第 2 部分 `#header-3`–`8`（LLM 结构、输入输出层）、第 10 部分 `#header-102`–`121`（MHA/GQA/MQA/MLA）。

## 学习目标

- [ ] 能写出自注意力的完整计算过程与每一步的张量形状
- [ ] 能解释为什么要除以 $\sqrt{d_k}$、为什么要多头、为什么要因果掩码
- [ ] 能对比 MHA / MQA / GQA / MLA，并手算 KV Cache 显存
- [ ] 能估算一层 Transformer 的参数量
- [ ] 能手写一个带 RoPE 和 GQA 的最小因果自注意力

## 0. 前置知识

矩阵乘法、softmax、对数；[第 1 课全景图](../01-全景图/01-大模型训练全景与算法地图.md)。

## 1. 直觉：注意力 = 带权重的查字典

把每个位置想成一次查询：

- **Query（查询）**：我在找什么信息？
- **Key（键）**：每个位置“我有什么标签”？
- **Value（值）**：每个位置“我实际的内容”。

用 Query 和所有 Key 做点积得到相关性分数 → softmax 变成权重 → 对 Value 加权求和。

**为什么取代 RNN**：

| | RNN | Transformer |
|---|---|---|
| 计算方式 | 一步步按顺序传递隐藏状态 | 所有位置并行计算 |
| 长距离依赖 | 信息要走很多步，梯度易衰减 | 任意两位置一步直达 |
| 训练并行 | 序列维度不能并行 | 序列维度完全并行（配合因果掩码） |
| 复杂度 | $O(T d^2)$ | $O(T^2 d)$（$T$ 长时是瓶颈） |

## 2. Decoder-Only Transformer 全景

```mermaid
flowchart TD
    T["输入 token ids<br/>[B, T]"] --> E["Token Embedding<br/>[B, T, d]"]
    E --> N1["RMSNorm"]
    N1 --> A["因果自注意力<br/>GQA + RoPE"]
    A --> R1(("+ 残差"))
    R1 --> N2["RMSNorm"]
    N2 --> F["SwiGLU FFN"]
    F --> R2(("+ 残差"))
    R2 -->|"× L 层"| N1
    R2 --> FN["Final RMSNorm"]
    FN --> H["LM Head<br/>d → 词表 V"]
    H --> LOG["Logits [B, T, V]"]
    LOG --> S["Softmax → 概率分布"]
```

> 上图是 LLaMA 式的 **Pre-Norm** 结构。原始 Transformer 和 GPT-2 用的是 Post-Norm、GELU、可学习位置编码；这些差异在 [第 4 课](MOC-大模型基础.md) 讲归一化时细说。

## 3. 自注意力：公式与形状

输入 $X \in \mathbb{R}^{B\times T\times d}$，单头（先不考虑多头）：

$$
Q = XW_Q,\quad K = XW_K,\quad V = XW_V \qquad (W_Q,W_K,W_V \in \mathbb{R}^{d\times d_k})
$$

$$
\text{scores} = \frac{QK^\top}{\sqrt{d_k}} \in \mathbb{R}^{B\times T\times T},\qquad
A = \text{softmax}(\text{scores} + M),\qquad
O = AV \in \mathbb{R}^{B\times T\times d_k}
$$

- **因果掩码** $M$：$M_{ij} = 0$（$j \le i$），$M_{ij} = -\infty$（$j > i$）。位置 $i$ 只能看自己和之前的位置。
- **缩放** $\sqrt{d_k}$：若 $q,k$ 各分量独立、均值 0、方差 1，则 $q\cdot k$ 的方差是 $d_k$、标准差 $\sqrt{d_k}$。不缩放时 logits 太大，softmax 会饱和成 one-hot，梯度趋近 0。除以 $\sqrt{d_k}$ 把方差拉回 1。

**多头注意力（MHA）**：把 $d$ 维切成 $h$ 个头，每头 $d_{head} = d/h$：

$$
\text{head}_i = \text{Attn}(XW_i^Q, XW_i^K, XW_i^V),\qquad
\text{MHA}(X) = \text{Concat}(\text{head}_1,\dots,\text{head}_h)\,W^O
$$

- 每个头在自己的子空间里学一种关系（指代、语法、位置、复制……）。
- 总计算量和单头 $d$ 维差不多，因为 $h \times d_{head} = d$。
- **训练时并行**：有了因果掩码，整条序列一次前向就能算出每个位置的“下一个 token 预测”，这就是 teacher forcing。

**逐步张量形状（单样本，$h$ 头）**：

| 步骤 | 表达式 | 形状 |
|---|---|---|
| 输入 | $X$ | $[T, d]$ |
| 投影 | $Q=XW_Q$ | $[T, h, d_{head}] \to [h, T, d_{head}]$ |
| 打分 | $QK^\top/\sqrt{d_{head}}$ | $[h, T, T]$ |
| 掩码 + softmax | $A$ | $[h, T, T]$ |
| 加权求和 | $AV$ | $[h, T, d_{head}]$ |
| 拼接 + 输出投影 | $\text{Concat}(h)\cdot W_O$ | $[T, d]$ |

## 4. 注意力变体：MHA → MQA → GQA → MLA

推理时每生成一个 token，都要把历史所有 token 的 K、V 读出来——**KV Cache 的显存和带宽**成了长上下文与高并发的头号瓶颈。变体都围绕“少存 K/V”做文章：

| 变体 | K/V 头数 | KV Cache 相对 MHA | 质量 | 代表模型 |
|---|---|---|---|---|
| **MHA** 多头注意力 | $h$ | 1× | 基线 | GPT-3、LLaMA-1 7B |
| **MQA** 多查询注意力 | 1 | $1/h$ | 略降 | PaLM、Falcon |
| **GQA** 分组查询注意力 | $g$（每组 $h/g$ 个 Q 头共享一组 K/V） | $g/h$ | 接近 MHA | LLaMA-2 70B（$g=8$）、LLaMA-3、Qwen、Mistral |
| **MLA** 多头潜在注意力 | 压缩为低维潜在向量 + 解耦 RoPE 键 | 约 GQA $g\approx2.25$ 的水平 | 不降反升 | DeepSeek-V2 / V3 |

**MLA 的核心**：不直接缓存 K、V，而是缓存一个低秩潜在向量 $c_t^{KV} \in \mathbb{R}^{d_c}$（DeepSeek-V2 中 $d_c = 512$）和一个用于 RoPE 的小向量 $k_t^R \in \mathbb{R}^{64}$；推理时用上投影矩阵还原 K、V。因为低秩压缩，每 token 每层只存 $512+64=576$ 个数。

**KV Cache 显存公式**：

$$
\text{Bytes} = 2 \times L \times n_{kv} \times d_{head} \times T \times \text{单元素字节数}
$$

（2 表示 K 和 V 各一份；$L$ 是层数，$n_{kv}$ 是 K/V 头数，$T$ 是上下文长度）

| 模型 | 配置 | 每 token | 4K 上下文 |
|---|---|---|---|
| LLaMA-2 7B（MHA） | $L=32,\ n_{kv}=32,\ d_{head}=128$，BF16 | $2\times32\times32\times128\times2 = 512$ KiB | **2 GiB** |
| LLaMA-2 70B（GQA） | $L=80,\ n_{kv}=8,\ d_{head}=128$，BF16 | $2\times80\times8\times128\times2 = 320$ KiB | **1.25 GiB** |
| DeepSeek-V2（MLA） | $L=60$，每层存 $576$ 个 BF16 数 | $60\times576\times2 \approx 67.5$ KiB | **~270 MiB** |

> 注意：KV Cache 只缓存 K 和 V，不缓存 Q。因为历史 token 的 Q 只在它自己那一步用过一次，之后再也不会被用到；而历史 token 的 K、V 会被后续每一个 token 反复查询。

## 5. 前馈网络 FFN 与残差

$$
\text{FFN}(x) = W_2\,\sigma(W_1 x),\qquad d_{ff} = 4d
$$

LLaMA 改成了 **SwiGLU**（三个矩阵）：

$$
\text{FFN}(x) = \big(\text{Swish}(xW_{gate}) \odot xW_{up}\big)W_{down},\qquad d_{ff}\approx \frac{8}{3}d,\quad \text{Swish}(z)=z\cdot\sigma(z)
$$

- FFN 占了每层约 **2/3** 的参数量，通常被认为是“知识存储”的地方。
- **残差连接** $x + \text{Sublayer}(\text{Norm}(x))$：给梯度一条直通通道，是深层网络可训练的关键（细节见[第 5 课](04-归一化激活与残差.md)）。

## 6. 位置编码（预告）

注意力本身是**置换不变**的：打乱输入顺序，输出只是跟着打乱，模型不知道谁前谁后。所以必须注入位置信息：

- 原始 Transformer：正弦位置编码加到 embedding 上；
- LLaMA 系：**RoPE**，把位置“旋转”进 Q、K，使内积只依赖相对位置；
- ALiBi：直接在注意力分数上加与距离成正比的负偏置。

详见 [第 4 课 位置编码：RoPE 与 ALiBi](03-位置编码-RoPE与ALiBi.md)。

## 7. 参数量与计算量

**单层参数量**（忽略 norm）：

| 部分 | MHA | GQA |
|---|---|---|
| 注意力 | $4d^2$（$W_Q,W_K,W_V,W_O$） | $2d^2 + 2d^2\frac{g}{h}$ |
| SwiGLU FFN | $3\,d\,d_{ff}$ | 同左 |

**例：LLaMA-7B**（$d=4096,\ d_{ff}=11008,\ L=32,\ V=32000$，MHA）：

- 注意力：$4\times4096^2 \approx 67.1\text{M}$
- FFN：$3\times4096\times11008 \approx 135.3\text{M}$
- 每层：$202.4\text{M}$，×32 层 ≈ $6.48\text{B}$
- 词嵌入：$32000\times4096\approx131\text{M}$
- 合计 ≈ **6.74B**，和“7B”对得上。

**计算量**：前向每 token 约 $2N$ FLOPs（$N$ 为参数量）；训练（前向 + 反向）约 $6N$ FLOPs。注意力部分每层约 $4T^2d$ FLOPs，序列短时 FFN 的 $O(Td^2)$ 占主导，上下文很长时注意力的 $O(T^2d)$ 才会超过它。

## 8. 最小实现（PyTorch）

```python
import torch
import torch.nn.functional as F
from torch import nn


def apply_rope(x, cos, sin):
    """x: [B, H, T, D]，D 为偶数；把相邻两维当作一对做二维旋转。"""
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


class CausalSelfAttention(nn.Module):
    """带 RoPE 与 GQA 的最小因果自注意力。"""

    def __init__(self, d_model, n_heads, n_kv_heads, max_len=2048, base=10000.0):
        super().__init__()
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.o_proj = nn.Linear(n_heads * self.d_head, d_model, bias=False)

        # RoPE 的 cos/sin 表：freqs[t, i] = t * base^(-2i/d_head)
        inv_freq = 1.0 / (base ** (torch.arange(0, self.d_head, 2).float() / self.d_head))
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, inv_freq)                       # [T, D/2]
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)
        self.register_buffer(
            "mask", torch.tril(torch.ones(max_len, max_len, dtype=torch.bool)),
            persistent=False,
        )

    def forward(self, x):                                      # x: [B, T, d_model]
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)

        cos, sin = self.cos[:T].view(1, 1, T, -1), self.sin[:T].view(1, 1, T, -1)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if self.n_kv_heads != self.n_heads:                    # GQA：复制 KV 头
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        att = (q @ k.transpose(-2, -1)) / self.d_head ** 0.5   # [B, H, T, T]
        att = att.masked_fill(~self.mask[:T, :T], float("-inf"))
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(y)


# 形状自检
if __name__ == "__main__":
    attn = CausalSelfAttention(d_model=512, n_heads=8, n_kv_heads=2)
    print(attn(torch.randn(2, 16, 512)).shape)   # torch.Size([2, 16, 512])
```

> 实际项目里直接用 `F.scaled_dot_product_attention(q, k, v, is_causal=True)`（底层会自动选 FlashAttention / Memory-Efficient Attention），上面的显式写法是为了看清每一步。

## 9. 易混点与面试高频

| 问题 | 要点 |
|---|---|
| 为什么要除以 $\sqrt{d_k}$？ | 点积方差随 $d_k$ 增长，不缩放 softmax 会饱和、梯度消失 |
| 多头为什么有效？ | 不同头在不同子空间学不同关系；计算量与单头相当 |
| MHA / MQA / GQA / MLA 的区别？ | 看 K/V 头数：$h$ / $1$ / $g$ / 低秩潜在向量；都是在 KV Cache 与质量之间取舍 |
| 为什么只缓存 K、V 不缓存 Q？ | 历史 Q 用完即弃，历史 K、V 会被后续 token 反复使用 |
| 因果掩码的作用？ | 保证位置 $i$ 只能看 $\le i$，从而训练时可并行、推理时自回归 |
| Pre-Norm vs Post-Norm？ | Pre-Norm 残差主干无归一化，深层梯度更顺，通常训练更稳；Post-Norm 需要 warmup 更小心 |
| 为什么 Decoder-Only 成了主流？ | 结构简单、scaling 好、天然统一生成与上下文学习；编码器-解码器在翻译等任务仍有优势 |
| 注意力的复杂度？ | $O(T^2 d)$ 时间、朴素实现 $O(T^2)$ 显存（FlashAttention 降到 $O(T)$） |

## 10. 五分钟复述

1. 画出 Decoder-Only 的一个 Block，说出每个张量的形状。
2. 写出自注意力公式，并解释 $\sqrt{d_k}$、mask、多头各起什么作用。
3. 说出 MHA / MQA / GQA / MLA 的 KV 头数与 KV Cache 公式，并现场算一遍 LLaMA-2 7B 的 4K 缓存。

## 11. 自测题

<details markdown="block"><summary>Q1：一个 32 层、GQA 8 组、d_head=128 的模型，BF16 权重，上下文 8192，KV Cache 多大？</summary>

每 token：$2\times32\times8\times128\times2\text{ B} = 131{,}072\text{ B} = 128\text{ KiB}$。
8192 token：$128\text{ KiB}\times8192 = 1\text{ GiB}$。这是**单个请求**的大小；并发 32 个请求就是 32 GiB。

</details>

<details markdown="block"><summary>Q2：MQA 为什么能加速解码，代价是什么？</summary>

解码阶段是**显存带宽受限**的：每生成一个 token 都要把全部 KV Cache 从显存读一遍。MQA 把 K/V 头从 $h$ 降到 1，KV Cache 缩小 $h$ 倍，读的数据少了，自然更快，还能开更大 batch。代价是所有查询头共享同一组 K/V，表达能力下降，质量会掉一些；GQA 是折中。

</details>

<details markdown="block"><summary>Q3：为什么说注意力的计算可以完全并行，而 RNN 不行？</summary>

注意力的输出是所有位置 Value 的加权和，权重由 $QK^\top$ 一次矩阵乘得到，序列维度上没有任何依赖。RNN 的 $h_t$ 依赖 $h_{t-1}$，只能串行。因果掩码让 Transformer 在训练时可以一次看到整条序列（每个位置只能看前面），推理时才逐步生成。

</details>

<details markdown="block"><summary>Q4：一层 d=4096、d_ff=11008、SwiGLU、MHA 的 Transformer，参数量大约多少？</summary>

注意力 $4d^2 = 67.1\text{M}$；SwiGLU FFN $3 d d_{ff} = 3\times4096\times11008 = 135.3\text{M}$；合计约 **202M**（norm 的参数量可忽略）。若换成 GQA $g=8, h=32$，注意力降到 $2d^2 + 2d^2\cdot\frac{8}{32} = 2.5d^2 = 41.9\text{M}$。

</details>

<details markdown="block"><summary>Q5：Pre-Norm 为什么比 Post-Norm 更容易训深？</summary>

Pre-Norm 把归一化放在子层**之前**，残差分支 $x + \text{Sublayer}(\text{Norm}(x))$ 里有一条从输入到输出的恒等通路，梯度可以沿残差直达浅层；Post-Norm 是 $\text{Norm}(x + \text{Sublayer}(x))$，每层输出都被归一化，深层网络梯度传播更困难，通常需要 warmup 和更精细的初始化。Pre-Norm 的代价是表示范数可能随深度增长，所以最后要再加一个 Final Norm。

</details>

<details markdown="block"><summary>Q6：注意力为什么是置换不变的？位置信息怎么加？</summary>

因为输出是 $\sum_j \text{softmax}(q_i\cdot k_j)\,v_j$，只取决于内容之间的相似度，和 token 在序列里的次序无关。加位置信息的方法有：正弦编码 / 可学习位置嵌入直接加到输入上；RoPE 把位置旋转进 Q、K；ALiBi 给分数加距离偏置。

</details>

## 12. 延伸阅读

- [LLM-RL-Visualized](https://github.com/changyeyu/LLM-RL-Visualized)：第 2 部分 `#header-3`–`8`（LLM 结构、生成与解码、输入输出层）、第 10 部分（MHA / GQA / MQA / MLA）
- 论文：[Attention Is All You Need](https://arxiv.org/abs/1706.03762)、[LLaMA](https://arxiv.org/abs/2302.13971)、[GQA](https://arxiv.org/abs/2305.13245)、[DeepSeek-V2（MLA）](https://arxiv.org/abs/2405.04434)
- 教程：[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)、[nanoGPT](https://github.com/karpathy/nanoGPT)、[LLM Visualization](https://bbycroft.net/llm)
- 下一课：[生成与解码策略](02-生成与解码策略.md)
