---
title: 第 21 课 · 从重要性采样到 PPO 裁剪目标
tags: [对齐算法, PPO, TRPO, 重要性采样]
status: ⬜
created: 2026-12-26
---

# 第 21 课 · 从重要性采样到 PPO 裁剪目标

**配套教材**　[第 15 章 PPO](../教材/ch15.md) · [全书目录](../00-导航/学习路线.md)

[课程目录](../00-导航/课程与实验.md) · [第 21 课代码](../实验/逐课/lesson21.py) · [本阶段](MOC-对齐算法.md)

**同一批回答可以重复训练几次，才不至于越改越偏？**

假设旧策略以 20% 的概率选择检查。采样结束后，模型已更新，现在检查概率变成 26%。旧样本仍然有用，但如果继续把它当作新策略原样产生的数据，就忽略了采样频率的变化。

PPO 记录抽样那一刻的概率，再比较当前概率。对于已经向有利方向移动很多的样本，它会削弱继续推动的收益。这个办法不能保证新旧策略的距离一定很小。

## 公式与推导

固定状态 $s$，设旧分布 $q$ 覆盖新分布 $p$ 的支持集。给期望中每项乘除以 $q(a)$，得到

$$
\sum_a p(a)f(a)=\sum_a q(a)\frac{p(a)}{q(a)}f(a).
$$

所以旧样本可用比率 $\rho=\exp(\ln p-\ln q)$ 加权。这里 $0.26/0.20=1.3$。完整轨迹还涉及状态分布变化，PPO 在旧状态上使用局部替代目标，不能由这个单步等式推出任意多轮更新都无偏。

TRPO 用平均 KL 约束限制更新。PPO-Clip 则最大化原项与裁剪项中较小者，优势 $A$ 在本轮固定。

$$
J=\min\{ \rho A,\ \mathrm{clip}(\rho,1-\epsilon,1+\epsilon)A\}
=\begin{cases}
A\min(\rho,1+\epsilon),& A\ge0,\\
A\max(\rho,1-\epsilon),& A<0.
\end{cases}
$$

第二行的最大值来自乘负数时不等号反向。取 $\epsilon=0.2$，比率 1.3 时，正优势 1 得到 1.2，负优势 -1 得到 -1.3。后者仍能推动坏动作的概率下降。

## 图解

```mermaid
flowchart TB
A["计算新旧概率比"] --> B{"优势的符号"}
B -->|零| Z["本项的策略目标为零"]
B -->|正| C{"比率超过上界吗"}
B -->|负| D{"比率低于下界吗"}
C -->|是| E["有利方向已够远，目标变平"]
D -->|是| E
C -->|否| F["保留原斜率"]
D -->|否| F
```

先判断优势符号，再判断比率落在哪一侧。图中截平的是单个样本的替代目标。

## 为什么仍要监测 KL

平台区间只让该样本的这一项局部导数为零。其他样本、价值损失、熵项和优化器动量仍可能改变同一个参数。实践中常同时查看新旧策略 KL、落在裁剪区间外的样本比例、熵和评价指标。比例超界也不必然表示这一项进入了平台区，还取决于优势方向。

采样策略的旧对数概率必须保存或可靠重算，并在同一批更新期间固定。每一步都拿当前策略覆盖分母，会丢失相对行为策略的累计变化。

## 代码实战

用中心差分测量目标斜率。特意避开两个拐点，在这些点左右导数不同。运行前先填一张正负优势各三列的表。

在包含 `实验` 文件夹的目录运行 `python3 -B 实验/逐课/lesson21.py`，也可以直接复制下方代码。仅使用 Python 标准库。

```python
from math import isclose

def objective(ratio, adv, eps=0.2):
    bounded = min(1+eps, max(1-eps, ratio))
    return min(ratio*adv, bounded*adv)

for a in (1, -1):
    for r in (0.7, 1.0, 1.3):
        h = 1e-5
        slope = (objective(r+h, a)-objective(r-h, a))/(2*h)
        flat = (a > 0 and r > 1.2) or (a < 0 and r < 0.8)
        assert isclose(slope, 0 if flat else a, abs_tol=1e-7)
        print("优势", a, "比率", r, "目标", round(objective(r,a), 3),
              "斜率", round(slope))
```

**运行结果**

```text
优势 1 比率 0.7 目标 0.7 斜率 1
优势 1 比率 1.0 目标 1.0 斜率 1
优势 1 比率 1.3 目标 1.2 斜率 0
优势 -1 比率 0.7 目标 -0.8 斜率 0
优势 -1 比率 1.0 目标 -1.0 斜率 -1
优势 -1 比率 1.3 目标 -1.3 斜率 -1
```

**反例**　若直接使用裁剪后的比率乘优势，负优势且比率 1.3 时也会进入平台。那会去掉降低坏动作概率的动力。把函数临时改成这个错误版本，检查哪一行先失败。

<div id="quiz" markdown="block"></div>

## 自测题

<details markdown="block"><summary>1. 正优势为 2，比率 0.6，目标是多少？</summary>

较小项是 1.2。好动作的概率变低，仍要保留改进动力。

</details>

<details markdown="block"><summary>2. 负优势为 -2，比率 0.6，目标是多少？</summary>

较小项是 -1.6。坏动作的概率已下降到下界之外。

</details>

<details markdown="block"><summary>3. 旧策略从来不采某动作，能靠比率修正吗？</summary>

不能。旧样本里没有该动作，重要性采样所需的支持条件不成立。

</details>

<details markdown="block"><summary>4. PPO 的旧策略与 RLHF 的参考模型是一回事吗？</summary>

旧策略记录这批动作由谁采样，参考模型提供更长期的行为约束。它们可能一开始相同，随后用途和更新频率不同。

</details>

## 对照原文

- [重要性采样](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-69)与[裁剪图](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-70)可配合正负斜率表阅读。
- 对照 [TRPO](https://arxiv.org/abs/1502.05477)、[PPO](https://arxiv.org/abs/1707.06347)和[分情况推导](https://spinningup.openai.com/en/latest/algorithms/ppo.html)。

[第 20 课 · RLHF 与 Bradley–Terry 奖励模型](../05-对齐算法/01-偏好数据与奖励模型.md) · [第 22 课 · 语言模型的 PPO 训练与逐词元 KL](../05-对齐算法/03-语言模型的PPO训练.md)
