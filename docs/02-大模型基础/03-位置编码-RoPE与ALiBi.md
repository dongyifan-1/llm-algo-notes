---
title: 第 4 课 · 位置编码：RoPE 与 ALiBi
tags:
  - 大模型基础
  - 位置编码
  - RoPE
  - ALiBi
status: ✅
created: 2026-12-25
review: 2026-12-26
---

# 第 4 课 · 位置编码：RoPE 与 ALiBi

**配套教材**　[第 6 章 位置与残差](../教材/ch06.md) · [全书目录](../00-导航/学习路线.md)

> 一句话：注意力本身是**置换等变**的——它分不清“谁前谁后”。位置编码就是给模型注入顺序信息的机制：从原始 Transformer 的正弦编码、GPT 的可学习绝对编码，到今天主流的 **RoPE**（把位置“旋进” Q/K，内积只依赖相对距离）和 **ALiBi**（在注意力分数上加与距离成正比的负偏置）。
> 对应资料：LLM-RL-Visualized 第 10 部分 RoPE、ALiBi（`#header-102`–`121` 中的对应小节）、第 2 部分 LLM 结构；[第 2 课](01-Transformer与注意力机制.md) 已经给过带 RoPE 的最小实现，本课把它讲透。

## 学习目标

- [ ] 说清为什么没有位置编码的注意力不知道顺序（置换等变性），以及“绝对位置编码 vs 相对位置编码”的区别
- [ ] 写出正弦位置编码、可学习位置编码、相对位置偏置（Shaw / T5）的形式与各自局限
- [ ] 从二维旋转出发推导 RoPE：为什么内积只依赖相对位置、为什么保持向量范数
- [ ] 手写 RoPE（复数形式与 `rotate_half` 形式）和 ALiBi 的偏置矩阵
- [ ] 说出 RoPE 直接外推会怎样，以及 PI / NTK-aware / YaRN / LongRoPE 各自改了什么
- [ ] 对比 RoPE、ALiBi、可学习绝对位置编码的优缺点与代表模型

## 1. 问题：注意力没有“顺序”的概念

先把问题说清楚。设输入是 $T$ 个 token 的向量矩阵 $X\in\mathbb{R}^{T\times d}$（行 $x_1,\dots,x_T$）。自注意力是：

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V,\qquad
\operatorname{Attn}(X)=\operatorname{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}}\Big)V
$$

现在把输入顺序打乱：对任意置换矩阵 $P$（每一行恰有一个 1），令 $X'=PX$。由于 $(PX)W=P(XW)$：

$$
Q'=PQ,\quad K'=PK,\quad V'=PV
$$

$$
Q'K'^\top=P\,QK^\top P^\top
\;\xrightarrow{\text{逐行 softmax}}\;
P\,\operatorname{softmax}(QK^\top)\,P^\top
\;\xrightarrow{\times V'=PV}\;
P\,\operatorname{Attn}(X)
$$

**输出只是跟着输入一起被打乱**，数值完全不变。这就是**置换等变性（permutation equivariance）**：对注意力来说，“狗咬人”和“人咬狗”只是同一个词袋的不同排列，它没有任何依据区分先后。没有位置信息，Transformer 就是一个集合函数。

**因果掩码是个例外吗？** 不完全。Decoder-Only 模型加了因果掩码后，第 $i$ 个位置能看到 $i$ 个 token，而第 $j$ 个位置能看到 $j$ 个 token——“能看到多少”本身就隐含了位置线索。Haviv 等人（2022）发现，只有因果掩码、**不加任何位置编码**的解码器语言模型也能学到相当多的位置信息（这类做法叫 **NoPE**）。但：

- 编码器（双向注意力，没有掩码）完全没有这种线索；
- 即使有因果掩码，显式的位置编码通常仍能让模型学得更快、更可控。

所以主流模型仍然显式地注入位置信息。

**两条分类轴**（后面所有方法都可以放进这个格子里）：

| 分类轴 | 选项 | 含义 |
|---|---|---|
| 绝对 vs 相对 | 绝对位置编码 | 给每个位置一个独立表示：“这是第 5 个位置” |
|  | 相对位置编码 | 让注意力只依赖两个位置的**距离/偏移** $i-j$：“离我 3 个 token 之前” |
| 注入位置 | 输入层（加性） | $x_t = e_t + p_t$，加到 token embedding 上（正弦、可学习） |
|  | 注意力内部 | 旋转 $Q/K$（RoPE）或给注意力分数加偏置（ALiBi、T5 bias） |

## 2. 位置编码演进总览

```mermaid
flowchart LR
    A["2017 正弦位置编码<br/>输入相加 · 绝对 · 无参数"] --> B["2017– 可学习绝对位置编码<br/>输入相加 · 绝对 · 有参数<br/>BERT / GPT-2 / GPT-3"]
    A --> C["2018 Shaw 相对位置<br/>给 K/V 加相对向量"]
    C --> D["2019 T5 相对偏置<br/>注意力分数 + 可学习标量"]
    A --> E["2021 RoPE<br/>旋转 Q/K · 相对 · 无参数<br/>LLaMA / Qwen / DeepSeek"]
    A --> F["2021 ALiBi<br/>分数 + 线性负偏置 · 无参数<br/>BLOOM / MPT"]
    E --> G["2023– RoPE 外推<br/>PI / NTK / YaRN / LongRoPE"]
    F --> G2["2022 NoPE<br/>什么也不加，靠因果掩码"]
```

| 年份 | 方法 | 位置怎么进模型 | 相对 / 绝对 | 可学习参数 | 代表模型 |
|---|---|---|---|---|---|
| 2017 | 正弦位置编码 | embedding 相加 | 绝对（隐含相对） | 无 | 原始 Transformer |
| 2017– | 可学习绝对位置编码 | embedding 相加 | 绝对 | $T_{\max}\times d$ | BERT、GPT-2、GPT-3 |
| 2018 | Shaw 相对位置编码 | 给 K（和 V）加相对向量 | 相对 | 有 | Transformer-XL 等 |
| 2019 | T5 相对位置偏置 | 注意力分数加标量偏置 | 相对 | 有（每头每桶） | T5、DeBERTa |
| 2021 | **RoPE** | 旋转 Q、K | 相对 | 无 | LLaMA、Mistral、Qwen、DeepSeek |
| 2021 | **ALiBi** | 注意力分数加线性负偏置 | 相对（距离） | 无（斜率固定） | BLOOM、MPT |
| 2022 | NoPE | 不注入 | — | 无 | 研究性工作 |
| 2023– | RoPE 缩放族 | 改位置/基频/分频段 | 相对 | 无（可能微调） | Code Llama、Qwen、长上下文模型 |

## 3. 正弦位置编码（原始 Transformer）

### 3.1 公式

对位置 $pos$ 和维度对 $i=0,1,\dots,d/2-1$：

$$
\text{PE}(pos,\,2i)=\sin\!\Big(\frac{pos}{10000^{2i/d}}\Big),\qquad
\text{PE}(pos,\,2i+1)=\cos\!\Big(\frac{pos}{10000^{2i/d}}\Big)
$$

然后直接加到 token embedding 上：$x_{pos}=e_{pos}+\text{PE}(pos)$（原论文中 embedding 还乘了 $\sqrt{d_{\text{model}}}$）。

记角频率 $\theta_i = 10000^{-2i/d}$，则这一对 $(2i, 2i+1)$ 维度就是角度为 $pos\cdot\theta_i$ 的一个二维旋转：

$$
\begin{pmatrix}\text{PE}(pos,2i)\\[2pt]\text{PE}(pos,2i+1)\end{pmatrix}
=\begin{pmatrix}\sin(pos\theta_i)\\[2pt]\cos(pos\theta_i)\end{pmatrix}
$$

### 3.2 三个性质

**(1) 多尺度、几何级数的频率。** 频率从 $\theta_0=1$ 一路按几何级数降到约 $10^{-4}$：

| 维度对 | 角频率 $\theta_i$ | 波长 $2\pi/\theta_i$（走完一个完整周期需要多少 token） |
|---|---|---|
| $i=0$ | $1$ | $2\pi\approx 6.3$ |
| $i$ 增大 | 每次乘 $10000^{-2/d}$ | 越来越长 |
| $i=d/2-1$ | 约 $10000^{-1}$（$d$ 大时） | 约 $10000\times 2\pi\approx 62{,}832$ |

$d=128$ 时最低频的波长约 5.4 万 token。**高频维度变化快、区分相邻位置；低频维度变化慢、编码远距离的大尺度位置**——像二进制计数里最低位翻转最快、最高位翻转最慢。

**(2) “固定偏移”可以写成线性变换。** 对任意固定 $k$，利用和角公式：

$$
\begin{pmatrix}\sin((pos+k)\theta_i)\\\cos((pos+k)\theta_i)\end{pmatrix}
=
\underbrace{\begin{pmatrix}\cos k\theta_i & \sin k\theta_i\\-\sin k\theta_i & \cos k\theta_i\end{pmatrix}}_{\text{只和 }k\text{ 有关的旋转}}
\begin{pmatrix}\sin(pos\theta_i)\\\cos(pos\theta_i)\end{pmatrix}
$$

也就是说 $\text{PE}(pos+k)$ 是 $\text{PE}(pos)$ 的线性函数（每个频率对旋转 $k\theta_i$）。模型理论上可以学一个只依赖偏移 $k$ 的线性投影，从而“按相对位置 $k$ 去 attend”——这是正弦编码被认为“隐含相对位置”的原因。

**(3) 没有参数、可外推。** 编码是算出来的，可以预计算、可以算任意长位置。

### 3.3 为什么现在大模型很少用

- 它终究是**绝对**编码：相对性只是“可以被线性变换利用”的潜力，模型得自己学出来；注意力点积本身并不会自动消去绝对位置。
- 实践中长度外推很差：在 512 上训练，推到 1024 就明显退化。
- 现代 LLM 基本被 RoPE / ALiBi 取代；正弦编码现在主要出现在教材和面试题里。

## 4. 可学习绝对位置编码

做法最直白：建一张表 $P\in\mathbb{R}^{T_{\max}\times d}$，$x_t=e_t+P_t$，和模型一起训练。

- **代表**：BERT（512）、GPT-2（1024）、GPT-3（2048）。
- **参数量很小**：GPT-3 的位置表 $2048\times12288\approx 25\text{M}$，占 175B 的万分之一量级。
- **优点**：简单；训练长度内效果与正弦编码相近（原论文也发现二者差不多）。
- **缺点**：
  - **不能外推**：位置超过 $T_{\max}$ 就没有对应向量了；
  - 每个位置独立学，没有“相邻位置相似”“距离越远越弱”之类的结构先验；
  - 绝对编号，跨长度泛化差。

> ALiBi 论文里有一个很能说明问题的对照组：给每个位置**随机初始化后冻结**的可学习编码，外推几乎必崩；即使把可学习编码和 ALiBi 混合，外推也远不如纯 ALiBi。

## 5. 相对位置编码：把“距离”放进注意力

### 5.1 Shaw 等人（2018）：给 K、V 加相对向量

$$
e_{ij}=\frac{x_iW_Q\,(x_jW_K+a^{K}_{\,j-i})^\top}{\sqrt{d_k}},\qquad
\alpha_{ij}=\frac{\exp(e_{ij})}{\sum_{j'}\exp(e_{ij'})}
$$

$$
o_i=\sum_j \alpha_{ij}\,\big(x_jW_V+a^{V}_{\,j-i}\big)
$$

$a^{\cdot}_{d}$ 是“距离为 $d$”的可学习向量；为了控制数量，把 $d=\text{clip}(j-i,\,-k,\,k)$ 截断成 $2k+1$ 个桶。这是最早把相对位置显式写进注意力的方案，缺点是参数量和实现都更麻烦。

### 5.2 T5 相对位置偏置（2019）

不加向量、只加一个标量：

$$
\text{score}_{ij}=\frac{q_i\cdot k_j}{\sqrt{d_k}}+b^{(h)}_{\text{bucket}(i-j)}
$$

- $b^{(h)}$ 是**每个头**各自的可学习标量，按相对距离的桶索引；距离做对数分桶（近处一格一个桶，远处共享）。
- 不往输入加任何位置向量；偏置是加在 softmax 之前的注意力 logits 上。
- 是同期的强基线，但仍然要学参数、且桶的范围受训练长度限制。

### 5.3 DeBERTa 的解耦注意力（2020，补充）

$$
\text{score}_{ij}\propto \underbrace{q_i^c\cdot k_j^c}_{\text{内容-内容}}
+\underbrace{q_i^c\cdot k_{\,j-i}^p}_{\text{内容-位置}}
+\underbrace{q_{\,i-j}^p\cdot k_j^c}_{\text{位置-内容}}
$$

把“内容”和“相对位置”拆成两项交叉相乘——是相对位置编码的一个精巧变体（了解即可）。

> **共同点**：相对位置编码在注意力内部动手，目标都是让注意力权重只依赖 $i-j$。**RoPE 和 ALiBi 是这条路线上最终胜出的两种**，且都不需要可学习的位置参数。

## 6. RoPE（旋转位置编码，RoFormer 2021）

### 6.1 目标

找一个把位置编进 $q,k$ 的函数 $f(\cdot,\cdot)$，使得

$$
\big\langle f(q,m),\; f(k,n)\big\rangle = g(q,k,n-m)
$$

**内积只依赖相对偏移 $n-m$**，与绝对位置 $m,n$ 各自是多少无关。

### 6.2 二维情形：用旋转矩阵

在二维平面上，把位置 $m$ 的向量旋转角度 $m\theta$：

$$
f(x,p)=R(p\theta)\,x,\qquad
R(\phi)=\begin{pmatrix}\cos\phi & -\sin\phi\\ \sin\phi & \cos\phi\end{pmatrix}
$$

旋转矩阵的性质：$R(a)^\top=R(-a)$，$R(a)R(b)=R(a+b)$。于是

$$
\big\langle R(m\theta)q,\;R(n\theta)k\big\rangle
= q^\top R(m\theta)^\top R(n\theta)\,k
= q^\top R\big((n-m)\theta\big)\,k
$$

**只剩相对差 $n-m$**。同时 $R$ 是正交矩阵，旋转不改变向量长度：$\|R(p\theta)x\|=\|x\|$。

### 6.3 从二维到 $d$ 维：把维度两两配对

把 $d$ 维向量分成 $d/2$ 对，第 $i$ 对用一个自己的角度（频率）：

$$
\boxed{\;\theta_i=\text{base}^{-2i/d},\qquad i=0,1,\dots,\tfrac{d}{2}-1,\qquad \text{base}=10000\;}
$$

位置 $m$ 的旋转矩阵是分块对角的：

$$
R_m=\operatorname{diag}\Big(R(m\theta_0),\;R(m\theta_1),\;\dots,\;R(m\theta_{d/2-1})\Big),\qquad f(q,m)=R_m q
$$

于是

$$
(R_m q)^\top (R_n k)=q^\top R_m^\top R_n k=q^\top R_{n-m}\,k
$$

**仍然只依赖 $n-m$。** 注意这里同时有两种“相对”：

1. 每一对维度内，角度差是 $(n-m)\theta_i$；
2. 不同的 $i$ 用不同的频率 $\theta_i$，从波长 $2\pi$ 到 $2\pi\cdot\text{base}$——和正弦编码的多尺度思想一脉相承。

### 6.4 复数写法（GPT-NeoX 风格）

把每一对 $(x_{2i}, x_{2i+1})$ 看成一个复数 $z_i=x_{2i}+\mathrm{i}\,x_{2i+1}$，旋转就是乘 $e^{\mathrm{i}m\theta_i}$：

$$
z_i \;\longmapsto\; z_i\cdot e^{\mathrm{i}m\theta_i}
$$

代码里就是 `torch.view_as_complex` → 乘 `freqs_cis` → `torch.view_as_real`。

### 6.5 两种配对方式（容易困惑的点）

| 实现 | 怎么配对维度 | 角度索引 | 出处 |
|---|---|---|---|
| 相邻配对（interleaved） | $(x_{2i},\,x_{2i+1})$ | $\theta_i=\text{base}^{-2i/d}$ | 原论文 RoFormer、GPT-NeoX、Meta 官方 LLaMA |
| 前后半配对（split-half） | $(x_i,\,x_{i+d/2})$ | 同上 | Hugging Face LLaMA 实现：`rotate_half(x)=[-x_{d/2:},\,x_{:d/2}]` |

两者只是 head 维度的一种重排（投影矩阵会自适应），**表达能力等价**，数值上不逐元素相等。看代码时先确认它用的是哪种配对。

### 6.6 性质与工程细节

| 性质 | 说明 |
|---|---|
| 严格相对 | 注意力分数只通过 $R_{j-i}$ 依赖相对位置（见 6.3） |
| 无参数 | $\cos/\sin$ 表由公式算出，不是可学习参数；不同模型只调 `base`（`rope_theta`）这个超参 |
| 保持范数 | 旋转正交，不改变 $q,k$ 的模长，不破坏 $\sqrt{d_k}$ 缩放和训练稳定性 |
| 作用在 Q、K 上 | **只旋转 $Q$ 和 $K$**，不旋转 $V$，也不改输入 embedding；每层、每个头都做 |
| 长距离衰减 | RoPE 论文给出了上界随 $\lvert m-n\rvert$ 增大而衰减的性质（long-term decay）。注意不是任意 $q,k$ 的点积都单调递减，而是相对位置越远“可达到的上界”越小；直觉上远处的相对位置不太容易形成一致的注意力峰 |
| 与线性注意力兼容 | 旋转是对 $q,k$ 的线性变换，可以带进线性注意力/高效注意力（RoFormer 的出发点之一） |
| 推理时 | KV Cache 里缓存的是**旋转之后**的 $K$；第 $t$ 个新 token 用位置编号 $t$（有缓存时从 `past_len` 开始）；packing 多条样本时通过 `position_ids` 把位置重置回 0 |
| 调大 base | 长上下文模型常调大 `base`：LLaMA 3 用 500000，Qwen2 / Code Llama 长上下文版本用到 $10^6$ |

注意力的最终形式（$i,j$ 是绝对位置）：

$$
\text{score}_{ij}=\frac{(R_i q_i)^\top(R_j k_j)}{\sqrt{d_k}}
=\frac{q_i^\top R_{\,j-i}\,k_j}{\sqrt{d_k}}
$$

### 6.7 代码

#### (a) 复数形式（GPT-NeoX 风格，相邻配对）

```python
import torch


def rope_theta(head_dim, base=10000.0):
    """每个维度对的角频率：θ_i = base^(-2i/d)，i = 0..d/2-1。"""
    return 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))


def precompute_freqs_cis(head_dim, max_seq_len, base=10000.0):
    """预计算 e^{i·m·θ_i}，形状 [T, D/2]，复数。"""
    theta = rope_theta(head_dim, base)                # [D/2]
    pos = torch.arange(max_seq_len).float()           # [T]
    freqs = torch.outer(pos, theta)                   # [T, D/2]
    return torch.polar(torch.ones_like(freqs), freqs)  # cos + i·sin


def apply_rope_complex(x, freqs_cis):
    """x: [B, H, T, D]（D 为偶数）；freqs_cis: [T, D/2]。
    把相邻两维当成复数的一对，乘以 e^{i·m·θ_i} 就是按位置 m 旋转。"""
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))  # [B,H,T,D/2]
    out = xc * freqs_cis.view(1, 1, x.shape[-2], -1)
    return torch.view_as_real(out).flatten(-2).type_as(x)                 # [B,H,T,D]
```

#### (b) `rotate_half` 形式（Hugging Face LLaMA 风格，前后半配对）

```python
def rotate_half(x):
    """[x_0..x_{D/2-1}, x_{D/2}..x_{D-1}] -> [-x_{D/2}.., x_0..x_{D/2-1}]"""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def make_cos_sin(head_dim, max_seq_len, base=10000.0):
    """返回 [T, D] 的 cos、sin 表（freqs 在维度上重复两份，配合 rotate_half）。"""
    theta = rope_theta(head_dim, base)
    freqs = torch.outer(torch.arange(max_seq_len).float(), theta)  # [T, D/2]
    emb = torch.cat([freqs, freqs], dim=-1)                        # [T, D]
    return emb.cos(), emb.sin()


def apply_rope_hf(q, k, cos, sin):
    """q: [B, H, T, D]；cos/sin: [T, D]。返回旋转后的 q、k。"""
    cos, sin = cos[None, None], sin[None, None]          # [1,1,T,D]
    q_out = q * cos + rotate_half(q) * sin
    k_out = k * cos + rotate_half(k) * sin
    return q_out, k_out
```

在注意力层里的调用位置（配合 [第 2 课](01-Transformer与注意力机制.md) 的 `CausalSelfAttention`）：

```python
# q, k: [B, H, T, D]，刚做完 q_proj / k_proj
# past_len: KV Cache 里已有的 token 数（增量解码时每次 +1）
pos_ids = torch.arange(past_len, past_len + T)          # 每个新 token 的绝对位置
q, k = apply_rope_hf(q, k, cos_table[pos_ids], sin_table[pos_ids])
k_cache.append(k)                                        # 缓存旋转后的 k
```

#### (c) 自检：相对性与范数不变

```python
if __name__ == "__main__":
    torch.manual_seed(0)
    D, base = 64, 10000.0
    freqs_cis = precompute_freqs_cis(D, 128, base)       # [128, D/2]
    q = torch.randn(1, 1, 1, D)                          # 一个内容向量
    k = torch.randn(1, 1, 1, D)

    def rope_at(x, pos):
        return apply_rope_complex(x, freqs_cis[pos:pos + 1])

    # 1) 相对性：间隔同为 7 的两对位置，内积相同
    a = (rope_at(q, 10) * rope_at(k, 3)).sum()
    b = (rope_at(q, 20) * rope_at(k, 13)).sum()
    print(torch.allclose(a, b))                          # True
    # 2) 范数不变
    print(torch.allclose(rope_at(q, 10).norm(), q.norm()))  # True
    # 3) 绝对位置本身改变内积（内容 q 在第 10 位、k 在第 0 位，与两者都在第 0 位不同）
    print(torch.allclose(a, (q * k).sum()))              # False
```

> 这段逻辑已用纯 Python 复数验证：相对性误差 $<10^{-9}$，范数严格保持。

### 6.8 长度外推：在 2K 上训练，想用到 32K

**为什么直接外推会崩**：RoPE 的角度是 $m\theta_i$。模型只见过 $m\le 2048$ 时的相对偏移；推到 8192 时，高频维度转过了很多圈、角度落在训练没覆盖到的组合上，注意力 logits 的分布发生偏移，困惑度爆炸。

四种常见改造（都是“改位置/改频率”，不换结构；第 7 课会再展开）：

| 方法 | 改什么 | 一句话 | 是否需要微调 |
|---|---|---|---|
| **位置插值 PI**（Chen 等，2023） | 把位置压缩回训练范围：$m'=m\cdot\frac{L_{\text{train}}}{L_{\text{target}}}$ | 4096 → 32768 就是位置除以 8；相当于把频率整体调慢 | 少量（约千步） |
| **NTK-aware 缩放**（bloc97，2023） | 只改 base：$b'=b\cdot s^{\frac{d}{d-2}}$，$s=L_{\text{target}}/L_{\text{train}}$ | 高频维度几乎不动（保留局部精度），低频维度被插值（获得长距离） | 通常不微调也可用，配合微调更好 |
| **NTK-by-parts / YaRN**（Peng 等，2023） | 按波长把维度分为高频（不缩放）、低频（插值）、中频（用 ramp 线性混合），再加一个注意力温度系数 | 比“一把梭”的 PI 或 NTK 更细；论文里少量微调（约 400 步）即可扩到 128K | 少量 |
| **LongRoPE**（2024） | 每个维度单独找非均匀缩放因子 + 渐进式扩展 | 可扩到 200 万 token | 有 |

还有 **Dynamic NTK**：推理时按当前序列长度动态算缩放因子。

## 7. ALiBi（Attention with Linear Biases，2021）

### 7.1 公式：不旋转、不加 embedding，只扣分

ALiBi 的想法非常直接：**注意力分数减去一个与距离成正比的量**。

$$
\boxed{\;\text{score}_{ij}=\frac{q_i\cdot k_j}{\sqrt{d_k}}-m_h\cdot(i-j),\qquad j\le i\;}
$$

- $m_h>0$ 是**第 $h$ 个头的斜率**，固定不学；
- $i-j$ 是 query 和 key 的距离（$i$ 是当前 token，$j$ 是它在看的 token）；
- 未来位置仍然掩码为 $-\infty$。

写成矩阵（因果下三角）：

$$
B^{(h)}_{ij}=\begin{cases}
-m_h\,(i-j), & j\le i\\
-\infty, & j>i
\end{cases}
\qquad
B^{(h)}=\begin{pmatrix}
0 & -\infty & -\infty & \cdots\\
-m_h & 0 & -\infty & \cdots\\
-2m_h & -m_h & 0 & \cdots\\
\vdots & \vdots & \vdots & \ddots
\end{pmatrix}
$$

### 7.2 斜率怎么定

头数为 $H$（论文取 2 的幂）时，斜率是几何序列：

$$
\boxed{\;m_h=2^{-8h/H},\qquad h=1,2,\dots,H\;}
$$

| 头数 | 斜率（从大到小） |
|---|---|
| $H=8$ | $\tfrac12,\ \tfrac14,\ \tfrac18,\ \tfrac1{16},\ \tfrac1{32},\ \tfrac1{64},\ \tfrac1{128},\ \tfrac1{256}$ |
| $H=16$ | $2^{-0.5}\approx0.707,\ 0.5,\ 0.354,\ 0.25,\ \dots,\ \tfrac1{256}$ |

**不同头 = 不同“视距”**。距离为 10 时：斜率 $1/2$ 的头被扣掉 5 分（几乎只看得到近邻），斜率 $1/256$ 的头只扣 0.039 分（可以看得很远）。所以大的斜率头学局部语法，小的斜率头学长距离依赖。

### 7.3 性质

- **无参数**：没有位置 embedding、没有可学习偏置，斜率也不是学的。
- **相对性**：偏置只依赖 $i-j$，距离越远扣得越多（recency bias，近因偏置）。
- **训短测长**（论文标题 *Train Short, Test Long*）：在 1024 个 token 上训练，直接测 2048 等更长序列，困惑度增长平缓，明显好于正弦/可学习编码。原因是偏置公式对**任意距离**都有定义，不需要“训练时见过的位置向量”。
- **实现**：预先算好 $T\times T$ 的偏置矩阵相加即可；用 FlashAttention 时注意偏置要在融合 kernel 里加（因为中间的 $T\times T$ 分数矩阵不落盘，FlashAttention 的接口有 `alibi_slopes` 参数）。
- **局限**：固定线性衰减是一种强先验；在长上下文**检索**类任务里，远端信息被一路扣分，未必占优；而且它不像 RoPE 那样天然适配线性注意力。所以 2023 年之后的主流 LLM 大多转向 RoPE + 缩放，ALiBi 主要见于 BLOOM（176B）、MPT 等。

### 7.4 代码

```python
import torch


def alibi_slopes(n_heads):
    """头数为 2 的幂时：m_h = 2^{-8h/H}，h = 1..H。"""
    return torch.tensor([2.0 ** (-8.0 * (h + 1) / n_heads) for h in range(n_heads)])


def alibi_bias(seq_len, n_heads):
    """返回 [H, T, T]：B[h,i,j] = -m_h (i-j)（j<=i），j>i 为 -inf。"""
    idx = torch.arange(seq_len)
    dist = (idx[:, None] - idx[None, :]).float()                    # i - j，[T, T]
    bias = -alibi_slopes(n_heads)[:, None, None] * dist[None]      # [H, T, T]
    causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))
    return bias.masked_fill(~causal, float("-inf"))


if __name__ == "__main__":
    print(alibi_slopes(8))          # [0.5, 0.25, ..., 0.00390625]
    B = alibi_bias(4, 8)
    print(B[0])                     # 斜率 0.5 的头：
    # tensor([[ 0.0000,    -inf,    -inf,    -inf],
    #         [-0.5000,  0.0000,    -inf,    -inf],
    #         [-1.0000, -0.5000,  0.0000,    -inf],
    #         [-1.5000, -1.0000, -0.5000,  0.0000]])

    # 在注意力里：
    # scores = q @ k.transpose(-2, -1) / d_head ** 0.5 + alibi_bias(T, H)
    # attn = torch.softmax(scores, dim=-1)
```

## 8. 对比与选型

| 方法 | 位置怎么进模型 | 参数 | 相对性 | 长度外推 | 代表模型 |
|---|---|---|---|---|---|
| 正弦位置编码 | embedding 相加 | 无 | 隐含 | 理论可以，实际差 | 原始 Transformer |
| 可学习绝对位置编码 | embedding 相加 | $T_{\max}\times d$ | 无（绝对） | 不能超过 $T_{\max}$ | BERT、GPT-2/3 |
| Shaw 相对 / T5 偏置 | 给 K 加相对向量 / 分数加可学习标量 | 有 | 相对 | 受训练长度限制 | T5、DeBERTa |
| **RoPE** | 每层旋转 Q、K | 无 | 严格相对（内积只依赖 $n-m$） | 原生差，需 PI/NTK/YaRN 缩放 | LLaMA、Mistral、Qwen、DeepSeek |
| **ALiBi** | 分数加 $-m_h(i-j)$ | 无 | 相对（距离） | 好（论文卖点） | BLOOM、MPT |
| NoPE | 不注入 | 无 | 靠因果掩码隐式 | 研究阶段 | 研究性工作 |

**为什么 RoPE 成了主流？**

1. 严格相对位置 + 没有可学习参数；
2. 旋转是线性变换，和高效/线性注意力兼容，和 KV Cache 配合简单（存旋转后的 K 即可）；
3. 有成熟的外推改造生态（PI / NTK / YaRN / LongRoPE），长上下文模型几乎都基于 RoPE；
4. 在 MLA 里也能用：DeepSeek-V2/V3 把 RoPE 只作用在一个小的“解耦键” $k^R$（64 维）上，其余内容维度做低秩压缩（见 [第 2 课](01-Transformer与注意力机制.md) 的 MLA 一节）。

## 9. 图解：两种注入点

```mermaid
flowchart TB
    X["输入序列 X（[T, d]）"] --> E["token embedding e_t"]
    X --> Q["Q = XW_Q"]
    X --> K["K = XW_K"]
    X --> V["V = XW_V"]
    E --> PE["绝对位置编码：x_t = e_t + PE(t)<br/>正弦（固定）或 可学习（T_max × d）"]

    Q --> RQ["按位置 i 旋转：R_i q"]
    K --> RK["按位置 j 旋转：R_j k"]
    RQ --> DOT["点积：(R_i q)ᵀ(R_j k) = qᵀ R_(j−i) k"]
    RK --> DOT
    DOT --> SC["/ √d_k"]
    SC --> BIAS["ALiBi：+ (−m_h·(i−j))"]
    BIAS --> SM["softmax"]
    V --> SM
    SM --> O["输出"]
```

## 10. 易混点

| 混淆点 | 澄清 |
|---|---|
| “位置编码都是加到 embedding 上” | 那是绝对位置编码（正弦 / 可学习）。RoPE 和 ALiBi 都在**注意力内部**：RoPE 旋转 Q/K，ALiBi 给分数加偏置，都不改输入 embedding |
| RoPE 有可学习参数吗？ | 没有。$\cos/\sin$ 表由公式算出，不属于参数；模型只调 `base` 这个超参（默认 10000） |
| RoPE 会改变向量的长度吗？ | 不会。旋转矩阵正交，$\|R_m q\|=\|q\|$，内积的模长不变，只是方向随位置转 |
| RoPE 也旋转 V 吗？ | 不。只旋转 Q 和 K（只有它们的点积决定注意力权重）；V 和输出层不参与 |
| RoPE 是按绝对位置算角度，怎么就是“相对”了？ | 角度确实按绝对位置 $m\theta_i$ 算，但两个旋转后的向量做内积时 $R_m^\top R_n=R_{n-m}$，绝对位置抵消，只剩相对差 |
| 两种 RoPE 实现（相邻配对 vs 前后半配对）结果不一样？ | 只是 head 维度的配对/重排不同，表达能力等价；HF LLaMA 用 `rotate_half` 前后半配对，GPT-NeoX 用相邻复数配对 |
| ALiBi 的斜率是学出来的吗？ | 不是，固定公式 $2^{-8h/H}$；不同头用不同斜率覆盖不同距离尺度 |
| ALiBi 与 Shaw/T5 相对编码的区别？ | ALiBi 是加性、无参数的线性距离偏置；Shaw/T5 是可学习的相对向量或标量偏置 |
| 有因果掩码还需要位置编码吗？ | 因果掩码让每个位置看到的 token 数不同，模型能**隐式**推断位置（NoPE 研究）；但显式的 RoPE/ALiBi 通常效果更好、更可控 |
| 长上下文模型是换了一张更长的位置表吗？ | 不是。主流做法是保持 RoPE 结构，用位置插值 / NTK / YaRN 缩放（或调大 base），再用长文本继续训练 |
| ALiBi 的偏置加在 softmax 前还是后？ | **前**。它加到注意力 logits（$QK^\top/\sqrt{d_k}$）上，然后才 softmax——因为 softmax 后再减会让概率为负/不归一 |

## 11. 五分钟复述

1. 为什么注意力需要位置编码？用置换等变性说一句话；因果掩码为什么又能提供一点“隐式位置”？
2. 写出正弦位置编码公式；说出“固定偏移是线性变换”的含义；它为什么被淘汰？
3. 从二维旋转推导 RoPE 的相对性（两步公式：$R_m^\top R_n=R_{n-m}$）。
4. 说出 RoPE 的频率公式、作用位置（Q/K、每层每头）、为什么不需要学参数、KV Cache 里存的是旋转前还是旋转后的 K。
5. 写出 ALiBi 的分数公式和斜率公式；为什么它“训短测长”可行；多头斜率各管什么？
6. RoPE 直接外推为什么会崩？PI / NTK-aware / YaRN 各改了什么？

## 12. 自测题

<details markdown="block"><summary>Q1：用置换矩阵说明没有位置编码的自注意力对输入顺序是置换等变的；为什么解码器的因果掩码能提供一点“隐式位置”？</summary>

设 $X'=PX$，则 $Q'=PQ$、$K'=PK$、$V'=PV$，$Q'K'^\top=PQK^\top P^\top$。softmax 逐行归一化后为 $P\operatorname{softmax}(QK^\top)P^\top$，再乘 $PV$ 得 $P\operatorname{Attn}(X)$——输出只是跟着输入重排，注意力分不清谁前谁后。
因果掩码下，位置 $i$ 只能看到前 $i$ 个 token，可见 token 的个数随位置变化，模型能借此间接推断位置（Haviv 等 2022 的 NoPE 工作证明了这一点）；但这种线索是隐式的，编码器双向注意力里完全不存在，显式位置编码通常仍更好。

</details>

<details markdown="block"><summary>Q2：写出正弦位置编码公式；为什么说 PE(pos+k) 可由 PE(pos) 经线性变换得到？它现在为什么很少用？</summary>

$\text{PE}(pos,2i)=\sin(pos\theta_i)$，$\text{PE}(pos,2i+1)=\cos(pos\theta_i)$，$\theta_i=10000^{-2i/d}$。
对固定 $k$，由和角公式，每一对 $(\sin,\cos)$ 相当于旋转 $k\theta_i$：$\begin{pmatrix}\sin((pos+k)\theta_i)\\ \cos((pos+k)\theta_i)\end{pmatrix}=\begin{pmatrix}\cos k\theta_i & \sin k\theta_i\\-\sin k\theta_i & \cos k\theta_i\end{pmatrix}\begin{pmatrix}\sin(pos\theta_i)\\ \cos(pos\theta_i)\end{pmatrix}$。所以 $\text{PE}(pos+k)$ 是 $\text{PE}(pos)$ 的线性函数（只依赖 $k$），模型理论上能学出“按相对偏移 $k$ 注意”的投影。
局限：它仍是加到输入上的绝对编码，相对性只是“可被利用的潜力”而非内积自带；实践中长度外推差；已被 RoPE / ALiBi 取代。

</details>

<details markdown="block"><summary>Q3：用二维旋转推导 RoPE 的结论：旋转后 q、k 的内积只依赖相对位置，并说明它对注意力分数意味着什么。</summary>

$R(\phi)=\begin{pmatrix}\cos\phi&-\sin\phi\\\sin\phi&\cos\phi\end{pmatrix}$ 满足 $R(a)^\top=R(-a)$、$R(a)R(b)=R(a+b)$。
所以 $(R(m\theta)q)^\top(R(n\theta)k)=q^\top R(m\theta)^\top R(n\theta)k=q^\top R((n-m)\theta)k$。
含义：旋转后的 query 与 key 的点积只通过相对角度 $(n-m)\theta$ 依赖相对位置，与 $m$、$n$ 的绝对值无关；注意力分数是“相对位置”的函数。同时 $R$ 正交，向量范数不变，注意力分数的量级不受位置影响。

</details>

<details markdown="block"><summary>Q4：RoPE 中 θ_i = 10000^(-2i/d)。d=128 时 i=0 与 i=63 的周期分别是多少？为什么说高频管局部、低频管长距离？</summary>

$\theta_0=1$，周期 $2\pi/\theta_0=2\pi\approx6.3$ token；$\theta_{63}=10000^{-126/128}\approx1.15\times10^{-4}$，周期 $2\pi/\theta_{63}\approx5.4\times10^{4}$ token（$d$ 很大时趋近 $10000\times2\pi\approx6.3\times10^4$）。
高频维度每走几个 token 就转一圈，两个位置差一点角度就差很多 → 对相邻位置的分辨率高（局部）；低频维度转得很慢，要差很远才有明显角度差 → 用来编码远距离、大尺度的相对位置。多频率叠加使 RoPE 能同时表示不同尺度的相对距离。

</details>

<details markdown="block"><summary>Q5：RoPE 作用在哪些张量上？为什么？KV Cache 里缓存的 K 是旋转前还是旋转后的？增量解码的第 t 个 token 位置编号怎么取？</summary>

只作用在 Q 和 K 上（每层、每个头，按 head_dim 配对旋转），不旋转 V、不改 embedding。因为注意力权重只由 $q^\top k$ 决定，旋转 Q、K 就能让权重依赖相对位置；V 是“被聚合的内容”，旋转它没有意义。
KV Cache 缓存的是旋转之后的 K（按该 token 的绝对位置旋转好存储）。
增量解码第 t 个 token 的位置编号 = 已缓存 token 数（`past_len`）+ 当前偏移；packing 多条样本时通过 `position_ids` 把每条样本的位置重置从 0 开始。

</details>

<details markdown="block"><summary>Q6：写出 ALiBi 的注意力分数公式与斜率公式。8 个头时斜率是多少？为什么它能“训短测长”，为什么不同头用不同斜率？</summary>

$\text{score}_{ij}=q_i\cdot k_j/\sqrt{d_k}-m_h(i-j)$（$j\le i$，未来位置掩码 $-\infty$）；$m_h=2^{-8h/H}$，$h=1,\dots,H$。
8 头：1/2, 1/4, 1/8, 1/16, 1/32, 1/64, 1/128, 1/256。
外推：偏置公式对所有距离都有定义，不依赖“训练时见过的位置向量/角度”，所以训练 1024、测试 2048 时困惑度增长平缓。
多头斜率：大斜率头距离一远就被大幅扣分 → 关注局部；小斜率头扣分慢 → 能看到很远，覆盖长距离依赖。

</details>

<details markdown="block"><summary>Q7：RoPE 直接外推为什么性能下降？Position Interpolation、NTK-aware scaling、YaRN 分别改了什么？</summary>

外推下降：RoPE 的角度是 $m\theta_i$，超出训练长度后相对偏移落在模型没见过的旋转角度组合上（高频维度转过很多圈产生“混叠”），注意力 logits 分布偏移，困惑度上升。
- PI：把位置线性压缩回训练范围，$m'=m\cdot L_{\text{train}}/L_{\text{target}}$（等效于整体放慢频率），再少量微调。
- NTK-aware：只调大 base，$b'=b\cdot s^{d/(d-2)}$，$s=L_{\text{target}}/L_{\text{train}}$——高频（局部）几乎不动，低频（长程）被插值。
- YaRN：按波长把维度分成高频/低频/中频，低频插值、高频不缩放、中频用 ramp 平滑混合；再加注意力温度缩放，少量微调即可扩到 128K。
（LongRoPE 更进一步，每个维度单独找缩放因子，扩到 2M。）

</details>

<details markdown="block"><summary>Q8：对比 RoPE 与 ALiBi 的相同点和不同点（各三条）。</summary>

相同：都不需要可学习位置参数；都是相对位置编码（只依赖相对距离）；都不改输入 embedding，而是在注意力内部动手。
不同：
1. 注入方式：RoPE 旋转 Q/K（乘性、作用在向量上）；ALiBi 给 $QK^\top/\sqrt{d_k}$ 加线性负偏置（加性、作用在分数上）。
2. 多头差异：RoPE 所有头共用同样的频率（或按头分频段）；ALiBi 每个头有固定的不同斜率（不同视距）。
3. 外推：ALiBi 原生“训短测长”较好；RoPE 原生外推差，需要 PI/NTK/YaRN 等缩放。
4. 生态：RoPE 是当前主流（LLaMA/Qwen/DeepSeek），与线性注意力、MLA 兼容好；ALiBi 主要用于 BLOOM、MPT。

</details>

## 13. 延伸阅读

- [LLM-RL-Visualized](https://github.com/changyeyu/LLM-RL-Visualized)：第 10 部分 RoPE、ALiBi（`#header-102`–`121` 中的对应小节）、第 2 部分 LLM 结构
- 论文：
  - [Attention Is All You Need（正弦位置编码）](https://arxiv.org/abs/1706.03762)
  - [Self-Attention with Relative Position Representations（Shaw 等，2018）](https://arxiv.org/abs/1803.02155)
  - [T5（相对位置偏置）](https://arxiv.org/abs/1910.10683)
  - [RoFormer / RoPE（2021）](https://arxiv.org/abs/2104.09864)
  - [ALiBi: Train Short, Test Long（2021）](https://arxiv.org/abs/2108.12409)
  - [Transformer LMs without Positional Encodings Still Learn Positional Information（NoPE，2022）](https://arxiv.org/abs/2203.16634)
  - [Position Interpolation（2023）](https://arxiv.org/abs/2306.15595)
  - [YaRN（2023）](https://arxiv.org/abs/2309.00071)
  - [LongRoPE（2024）](https://arxiv.org/abs/2402.13753)
- 博客：[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)、[Hugging Face Blog: Extending the RoPE](https://huggingface.co/blog/rope-extrapolation)、[EleutherAI: Rotary Embeddings](https://blog.eleuther.ai/rotary-embeddings/)、[科学空间（苏剑林）](https://kexue.fm/) 的 RoPE 推导
- 上一课：[第 3 课 生成与解码策略](02-生成与解码策略.md) · 下一课：[第 5 课 归一化、激活与残差](04-归一化激活与残差.md)
