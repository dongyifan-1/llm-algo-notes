---
title: 第 12 课 · LoRA 的低秩更新与量化微调
tags: [预训练与微调, LoRA, QLoRA, DoRA]
status: ⬜
created: 2026-12-26
---

# 第 12 课 · LoRA 的低秩更新与量化微调

**配套教材**　[第 10 章 LoRA 与 PEFT](../教材/ch10.md) · [全书目录](../00-导航/学习路线.md)

[课程目录](../00-导航/课程与实验.md) · [第 12 课代码](../实验/逐课/lesson12.py) · [本阶段](MOC-预训练与微调.md)

**一张大的权重矩阵，能否用两个小矩阵记录改动？**

想象要为许多类别增加一个共同的判断依据。先从输入提取少量特征，再决定这些特征对各个输出的影响，就能复用一部分计算。LoRA 把这种限制放在权重的增量上。原矩阵仍可以是满秩的。

本课使用列向量。输入宽度为 $k$，输出宽度为 $d$。做题前先把维度标在每个矩阵旁边。

## 公式与推导

冻结 $W_0\in\mathbb R^{d\times k}$，先用 $A\in\mathbb R^{r\times k}$ 把输入压到 $r$ 维，再用 $B\in\mathbb R^{d\times r}$ 映射回输出。标准缩放取 $s=\alpha/r$。

$$
y=W_0x+sB(Ax)=(W_0+sBA)x.
$$

因为 $BA$ 的每一列都是 $B$ 的列向量的线性组合，增量的秩至多为 $r$。训练参数从 $dk$ 变为 $rk+dr$。当 $d=k=4096,r=8$，可训练增量占原投影参数的 $16/4096$，约 0.39%。

**第一次更新谁先动？** 令 $g=\partial L/\partial y$。一次微小改动满足 $\mathrm dy=s(\mathrm dB)Ax+sB(\mathrm dA)x$。把它代入 $\mathrm dL=g^\top\mathrm dy$ 并收集系数。

$$
\nabla_B L=s\,g(Ax)^\top,\qquad
\nabla_A L=s\,B^\top g x^\top.
$$

常见初始化令 $A$ 随机、$B=0$，初始输出等于原模型。第一次来自数据的 $A$ 梯度为零，$B$ 通常能获得梯度。如果两者都从零开始，两边的梯度都为零。

## 图解

```mermaid
flowchart TB
X["输入 x"] --> W["冻结矩阵 W0"]
X --> A["A 提取 r 个特征"]
A --> B["B 恢复输出宽度"]
B --> S["乘缩放系数"]
W --> Y["相加得到 y"]
S --> Y
```

左右两条路径接收同一输入。加法发生在输出空间。关闭随机失活，并在相同数值精度下比较两种写法。

## 读懂几个变体

| 方法 | 主要调整 | 实验应控制什么 |
|---|---|---|
| AdaLoRA | 按重要性给不同投影分配秩预算 | 总参数预算和训练步数 |
| QLoRA | 量化冻结主干，用较高精度计算低秩分支 | 存储精度、计算精度、峰值显存 |
| DoRA | 单独学习权重幅度，用低秩更新调整方向 | 幅度参数也要计入 |

QLoRA 论文还介绍了 NF4、对量化常数再次量化和分页优化器。若部署时要把增量合回低比特主干，反量化、相加、再量化可能产生误差。需要比较合并前后的分数。

## 代码实战

用秩 1 更新一个二维投影。训练三次，检查第一步梯度和最终合并结果。为了能逐项验算，令缩放为 1，损失取各输出平方误差之和的一半。

在包含 `实验` 文件夹的目录运行 `python3 -B 实验/逐课/lesson12.py`，也可以直接复制下方代码。仅使用 Python 标准库。

```python
from math import isclose

def dot(a, b):
    return sum(u*v for u, v in zip(a, b))

W = [[1., 0.], [0., 1.]]
x, target = [1., 2.], [2., 1.]
a, b = [1., 0.], [0., 0.]
for step in range(3):
    h = dot(a, x)
    y = [dot(row, x)+v*h for row, v in zip(W, b)]
    g = [u-v for u, v in zip(y, target)]
    da = [dot(b, g)*u for u in x]
    db = [v*h for v in g]
    if step == 0:
        assert da == [0., 0.] and db == [-1., 1.]
    print(step, "损失", round(dot(g, g)/2, 6))
    a = [u-0.1*v for u, v in zip(a, da)]
    b = [u-0.1*v for u, v in zip(b, db)]

for row, v in zip(W, b):
    merged = [w+v*u for w, u in zip(row, a)]
    for t in (x, [3., -2.]):
        assert isclose(dot(merged, t), dot(row, t)+v*dot(a, t))
print("两个输入的合并检查通过")
```

**运行结果**

```text
0 损失 1.0
1 损失 0.81
2 损失 0.62869
两个输入的合并检查通过
```

**检查顺序**　先用旧的 $A,B$ 同时算出梯度，再更新。若先更新 $B$ 然后拿新的 $B$ 算 $A$ 的梯度，第一步检查就会失效。把 `a` 改成零向量，先在纸上写出两个梯度，再看程序在哪一步报警。

<div id="quiz" markdown="block"></div>

## 自测题

<details markdown="block"><summary>1. 秩 8 能保证增量恰好有 8 个独立方向吗？</summary>

只能保证至多 8 个。若 B 的列相关，实际秩会更低。

</details>

<details markdown="block"><summary>2. 输入 1024、输出 2048、秩 4，需要几个增量参数？</summary>

4 乘以两个宽度之和，共 12288 个，不计偏置。

</details>

<details markdown="block"><summary>3. 为什么合并验证要用第二个输入？</summary>

单个输入只能检查一个方向。两个线性独立输入在二维能覆盖整个输入空间。

</details>

<details markdown="block"><summary>4. QLoRA 的 4 位意味着梯度也只有 4 位吗？</summary>

这里的 4 位主要描述冻结基座权重存储。计算、适配器和优化器各有自己的精度设置。

</details>

## 对照原文

- [LoRA 原理图](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-10)、[原论文](https://arxiv.org/abs/2106.09685)与[微调笔记本](https://github.com/liguodongiot/llm-action/blob/main/llm-train/peft/clm/peft_lora_clm.ipynb)可核对秩与缩放。
- 进一步比较 [AdaLoRA](https://arxiv.org/abs/2303.10512)、[QLoRA](https://arxiv.org/abs/2305.14314)与 [DoRA](https://arxiv.org/abs/2402.09353)。

[第 11 课 · 参数高效微调怎样选择训练位置](../03-预训练与微调/03-参数高效微调.md) · [第 13 课 · 数据配比、去重与知识蒸馏](../03-预训练与微调/05-数据配比与蒸馏.md)
