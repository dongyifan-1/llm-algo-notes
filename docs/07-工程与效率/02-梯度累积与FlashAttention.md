---
title: 第 33 课 · 梯度累积、重计算与 FlashAttention
tags: [工程与效率, 梯度累积, 重计算, FlashAttention]
status: ⬜
created: 2026-12-26
---

# 第 33 课 · 梯度累积、重计算与 FlashAttention

**配套教材**　[第 21 章 训练优化](../教材/ch21.md) · [全书目录](../00-导航/学习路线.md)

[课程目录](../00-导航/课程与实验.md) · [第 33 课代码](../实验/逐课/lesson33.py) · [本阶段](MOC-工程与效率.md)

**一次训练放不下，应该把什么拆小，什么延后重算？**

先把显存使用分三类。参数与优化器状态需要跨训练步保留，激活供反向传播使用，注意力分数等中间量还涉及不同层级存储间的数据搬运。梯度累积、激活重计算和 FlashAttention 分别从不同位置减少压力。

同一个办法并不能同时解决所有问题。模型权重本身放不下时，继续减小微批量也不一定有用。

## 公式与推导

**先推梯度累积。** 微批 $i$ 有 $n_i$ 个有效词元，平均损失为 $L_i$。整批按有效词元平均，于是

$$
\nabla L=\frac{\sum_i n_i\nabla L_i}{\sum_i n_i}.
$$

两个微批分别有 1 和 3 个目标，平均梯度为 2 和 0，正确整批梯度为 0.5。若直接把两次平均梯度再平均，会得到 1。要在全部微批完成后再统一裁剪、更新参数和推进按步调度器。

**再推在线 softmax。** 对一个查询，分数为 $s_j$，值向量为 $v_j$。已处理块用最大值 $m$、分母 $l=\sum e^{s_j-m}$ 和分子 $u=\sum e^{s_j-m}v_j$ 表示。新块最大值可能更大，设合并后的最大值为 $m'$。旧项统一乘 $e^{m-m'}$ 即可换到同一个尺度。

$$
\begin{aligned}
l' &= e^{m-m'}l+\sum_{j\in B}e^{s_j-m'},\\
u' &= e^{m-m'}u+\sum_{j\in B}e^{s_j-m'}v_j,\\
o' &= u'/l'.
\end{aligned}
$$

这个等式解释了为什么不必先把整行所有权重存下来。分母和分子必须一起重标定。

## 图解

```mermaid
flowchart TB
A["一个查询，依次读键值块"] --> B["求新全局最大值"]
C["旧最大值、分母和分子"] --> D["统一到新尺度"]
B --> D
D --> E["加入当前块的贡献"]
E --> F{"还有块吗"}
F -->|有| B
F -->|没有| G["分子除以分母"]
```

每块都与已有统计量合并。分数块用完即可释放，最终得到与直接归一化相同的数学结果。

## 重计算省下的是哪一部分

在 $L$ 层等宽串行网络的粗略模型里，每隔 $k$ 层保留一个检查点。约需保存 $L/k$ 份边界激活，反向时同时恢复约 $k$ 层。令 $f(k)=L/k+k$，求导得到 $1-L/k^2=0$，理想化最小点在 $\sqrt L$ 附近。实际分层的激活大小、计算成本和随机数状态都要考虑。

FlashAttention 使用分块计算、在线归一化和专门的反向实现减少读写。标准稠密注意力仍计算平方量级的位置配对。下面只实现单个查询与标量值的合并数学。

## 代码实战

分数故意取到 1000 以上，直接算指数容易溢出。用整行稳定算法作基准，改变分块宽度并检查输出。

在包含 `实验` 文件夹的目录运行 `python3 -B 实验/逐课/lesson33.py`，也可以直接复制下方代码。仅使用 Python 标准库。

```python
from math import exp, isclose

scores = [1000., 999., 1002., 998., 1001.]
values = [1., 4., 2., 3., 9.]
def blocked(width):
    m, den, num = -float("inf"), 0., 0.
    for i in range(0, len(scores), width):
        block = scores[i:i+width]
        top = max(m, max(block))
        factor = exp(m-top)
        weights = [exp(s-top) for s in block]
        den = den*factor + sum(weights)
        num = num*factor + sum(w*v for w, v in zip(weights, values[i:i+width]))
        m = top
    return num/den

w = [exp(x-max(scores)) for x in scores]
expected = sum(a*b for a,b in zip(w, values))/sum(w)
for width in (1, 2, 3, 5):
    out = blocked(width)
    print("块宽", width, "结果", round(out, 6))
    assert isclose(out, expected, abs_tol=1e-12)
```

**运行结果**

```text
块宽 1 结果 3.627749
块宽 2 结果 3.627749
块宽 3 结果 3.627749
块宽 5 结果 3.627749
```

**故意漏掉一步**　把分子更新中的 `num*factor` 改为 `num`。当后面的块出现更大分数时，之前的分子被高估。若某块全部被掩码屏蔽，实际实现还要跳过空块或显式处理，避免负无穷相减。

<div id="quiz" markdown="block"></div>

## 自测题

<details markdown="block"><summary>1. 梯度累积会减少最终需要保存的模型参数吗？</summary>

不会。它主要允许一次只保存较小微批的激活。

</details>

<details markdown="block"><summary>2. 每个微批更新一次权重，再平均损失，等价吗？</summary>

通常不等价。后一个微批已经在不同参数上计算梯度，优化器状态也更新了多次。

</details>

<details markdown="block"><summary>3. 64 层等宽模型按简化公式选多少层一段？</summary>

约 8 层。边界和段内两项合计约 16 份，不含其他内存。

</details>

<details markdown="block"><summary>4. FlashAttention 是否通过丢弃低分词元加速？</summary>

这里的数学仍计算全部合法位置。核心是改变分块和存储方式，浮点舍入可能造成细小差异。

</details>

## 对照原文

- [梯度累积](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-107)、[激活重计算](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-108)、[检查点论文](https://arxiv.org/abs/1604.06174)与 [FlashAttention](https://arxiv.org/abs/2205.14135)。

[第 32 课 · 数值格式、舍入误差与混合精度](../07-工程与效率/01-数值格式与混合精度.md) · [第 34 课 · 分布式并行、ZeRO 与 FSDP](../07-工程与效率/03-分布式并行与ZeRO.md)
