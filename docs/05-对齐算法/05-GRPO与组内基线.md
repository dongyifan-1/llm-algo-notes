---
title: 第 24 课 · GRPO、RLOO 与 ReMax 的优势估计
tags: [对齐算法, GRPO, RLOO, ReMax]
status: ⬜
created: 2026-12-26
---

# 第 24 课 · GRPO、RLOO 与 ReMax 的优势估计

**配套教材**　[第 17 章 GRPO](../教材/ch17.md) · [全书目录](../00-导航/学习路线.md)

[课程目录](../00-导航/课程与实验.md) · [第 24 课代码](../实验/逐课/lesson24.py) · [本阶段](MOC-对齐算法.md)

**同一道题生成四个答案，能省掉价值网络吗？**

对一道题，四份回答的最终得分是 0、0、1、1。若把同题同批的表现作为基准，两条正确回答应得到正信号，另外两条得到负信号。组相对策略优化（GRPO）可以据此构造优势，不必另外训练一个 Critic。

它仍然需要某种打分方式。评分可以来自规则，也可以来自模型。省下了价值网络，代价是要生成同一提示下的多条回答。

## 公式与推导

设同题独立抽样 $G$ 次，得分 $r_i$。先减去组均值，再用组内标准差缩放。这里用总体标准差，零方差组单独处理。

$$
\bar r=\frac1G\sum_i r_i,\qquad
s^2=\frac1G\sum_i(r_i-\bar r)^2,\qquad
A_i=\frac{r_i-\bar r}{s}\quad(s>0).
$$

例子中均值与标准差都是 0.5，优势为 $(-1,-1,1,1)$。若库函数使用样本标准差，绝对值会变成 $\sqrt{3}/2$。复现前先确认分母。

RLOO 用其他答案作基线。利用 $\sum_{j\ne i}r_j=G\bar r-r_i$，可得

$$
A_i^{\rm LOO}=r_i-\frac{G\bar r-r_i}{G-1}
=\frac G{G-1}(r_i-\bar r).
$$

在其他样本与当前动作条件独立时，留一基线不使用当前样本自己的奖励。GRPO 的标准差还依赖本组结果，不能把它当成同一个常数缩放。

## 图解

```mermaid
flowchart TB
Q["固定同一道题"] --> G["旧策略采样四份回答"]
G --> R["分别打分"]
R --> A["同组中心化并缩放"]
G --> P["逐词元计算新旧比率"]
A --> C["裁剪策略目标"]
P --> C
C --> U["按有效长度聚合，可加参考约束"]
```

奖励在同一道题的多份回答之间比较，新旧概率比在各个词元处计算。两者共同决定裁剪目标。

## 如何从一个分数更新一串词元

在结果奖励版 GRPO 中，同一回答的每个有效词元可共享 $A_i$。把第 21 课的裁剪项写成 $c(\rho,A)$，常见的原始聚合形式为

$$
J=\frac1G\sum_i\frac1{T_i}\sum_t
\left[c(\rho_{it},A_i)-\beta k_{it}\right].
$$

$T_i$ 是回答长度，$k_{it}$ 是参考偏离的估计量。逐序列平均与全体词元平均对长回答分配的权重不同。若所有人同分，标准差为零。跳过该组或用小量稳定分母都可以避免除零，此时相对奖励项没有区分信号，单独的 KL 项仍可能有梯度。

ReMax 另选贪心解码的奖励作基线。它随提示与模型而变，计算需要额外生成贪心回答，策略梯度中通常不沿基线反传。

## 代码实战

对三组成绩同时算三种优势。留意把所有得分平移后哪些量变化，以及 ReMax 的基线要不要同步平移。

在包含 `实验` 文件夹的目录运行 `python3 -B 实验/逐课/lesson24.py`，也可以直接复制下方代码。仅使用 Python 标准库。

```python
from statistics import mean, pstdev
from math import isclose

def compare(r, greedy):
    assert len(r) > 1
    mu, s = mean(r), pstdev(r)
    group = [(v-mu)/s if s else 0 for v in r]
    loo = [v-(sum(r)-v)/(len(r)-1) for v in r]
    remax = [v-greedy for v in r]
    assert isclose(sum(group), 0, abs_tol=1e-9)
    assert isclose(sum(loo), 0, abs_tol=1e-9)
    for name, a in zip(("GRPO","RLOO","ReMax"), (group, loo, remax)):
        print(name, [round(x, 3) for x in a])
    return group

a = compare([0,0,1,1], 1)
b = compare([2,2,4,4], 4)
c = compare([1,1,1,1], 0)
assert a == b and c == [0]*4
```

**运行结果**

```text
GRPO [-1.0, -1.0, 1.0, 1.0]
RLOO [-0.667, -0.667, 0.667, 0.667]
ReMax [-1, -1, 0, 0]
GRPO [-1.0, -1.0, 1.0, 1.0]
RLOO [-1.333, -1.333, 1.333, 1.333]
ReMax [-2, -2, 0, 0]
GRPO [0, 0, 0, 0]
RLOO [0.0, 0.0, 0.0, 0.0]
ReMax [1, 1, 1, 1]
```

**读结果**　第二组经过正比例缩放和平移，标准化优势保持原值，留一优势扩大了两倍。最后一组没有组内差异，但全体都比贪心基线好。把这一组换成单个样本，思考留一估计还剩几个基线样本。

<div id="quiz" markdown="block"></div>

## 自测题

<details markdown="block"><summary>1. 为什么不直接把不同问题的奖励放在一组？</summary>

题目难度和奖励尺度可能不同。容易题的高分会被误当成回答相对于该题的进步。

</details>

<details markdown="block"><summary>2. 四条全错是否意味着一定没有任何参数变化？</summary>

只说明本例的相对奖励项为零。正则项、别的组和优化器状态仍可能推动参数变化。

</details>

<details markdown="block"><summary>3. 把奖励乘以正数，标准化结果一定精确不变吗？</summary>

非零方差且不加稳定项的数学表达式不变。固定稳定项、舍入和截断会破坏精确等价。

</details>

<details markdown="block"><summary>4. 没有 Critic 是否就不需要奖励模型了？</summary>

两者职责不同。可以用奖励模型打分，也可用规则。Critic 负责预测预期回报。

</details>

## 对照原文

- [PPO 与 GRPO 图](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-72)及 [DeepSeekMath 第 4 节](https://arxiv.org/abs/2402.03300)。
- [RLOO](https://arxiv.org/abs/2402.14740)、[ReMax](https://arxiv.org/abs/2310.10505)与 [TRL 的 GRPO 说明](https://huggingface.co/docs/trl/en/grpo_trainer)有助于核对实现差别。

[第 23 课 · 从 KL 正则目标推导 DPO](../05-对齐算法/04-DPO与偏好优化.md) · [第 25 课 · 可验证奖励与 DeepSeek-R1 的训练安排](../05-对齐算法/06-可验证奖励与R1.md)
