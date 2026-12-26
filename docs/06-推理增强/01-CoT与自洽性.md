---
title: 第 27 课 · 思维链提示与自洽性投票
tags: [推理增强, CoT, Self-Consistency]
status: ⬜
created: 2026-12-26
---

# 第 27 课 · 思维链提示与自洽性投票

**配套教材**　[第 20 章 复杂推理](../教材/ch20.md) · [第 26 章 论文复现](../教材/ch26.md) · [全书目录](../00-导航/学习路线.md)

[课程目录](../00-导航/课程与实验.md) · [第 27 课代码](../实验/逐课/lesson27.py) · [本阶段](MOC-推理增强.md)

**同一道题问五遍，再投票，会比只问一遍更可靠吗？**

一道小学题要求把 3 盒每盒 4 支的铅笔平均分给 2 人。可以直接猜一个数字，也可以先算总数再做分配。思维链提示（CoT）通过示例或要求提供可检查的中间步骤，把复合计算拆开。中间文字依然可能包含错误，解释流畅也不能证明结论成立。

自洽性方法从同一问题抽取多份解答，提取最终答案并聚合。两种不同解法都得到 6，就为同一个结果贡献两票。

## 公式与推导

记题目为 $x$，一条解答路径为 $z$，最终答案为 $a$。按全概率公式，

$$
P(a\mid x)=\sum_zP(z\mid x)P(a\mid x,z).
$$

直接列出所有路径很难。若从同一个生成分布独立抽取 $n$ 次，规范化答案后，频率估计为 $\hat p(a)=\frac1n\sum_i\mathbf1[a_i=a]$。选择频率最高的答案，就是用样本近似比较答案的总概率。

**先看只有两个答案的情况。** 设单次正确率为 $p$。三次投票中，恰好两次正确有三种排列，三次正确有一种。

$$
P_{\rm vote}=3p^2(1-p)+p^3,\qquad
P_{\rm vote}-p=p(1-p)(2p-1).
$$

当 $p=0.7$，三次投票的正确率为 0.784。当 $p=0.3$，正确率反而降到 0.216。这里依赖同一题上独立同分布的二元判断。真实问题可有多个错误候选，票数第一也可能没有过半。

## 图解

```mermaid
flowchart TB
X["同一道分配题"] --> A["解答甲，输出 6"]
X --> B["解答乙，输出 6.0"]
X --> C["解答丙，输出 12"]
A --> D["精确数值规范化"]
B --> D
C --> D
D --> E["6 有两票，12 有一票"]
```

把表达方式不同但数值相同的答案合并。先定义规范化规则，再看票数，避免事后按正确答案改规则。

## 怎样设计一次公平对照

同一批题上记录直接回答、单次分步解答和多次分步解答的正确率。限制各组可用的总词元数，同时记录实际消耗。固定题目与评分器，改变是否提供示例或采样次数。若仅把同一份确定性回答复制五遍，五票仍只有一份信息。

数字题需要先检查单位。6 元和 6 分的数值文本相同，含义不同。开放式文本无法简单按字符串计数，可以先按任务规则归类，保留无法判定项与平票。

## 代码实战

以下程序用有理数合并等价写法，再穷举三次投票的所有结果。输入已经过单位核对，只接受纯数字或分数。

在包含 `实验` 文件夹的目录运行 `python3 -B 实验/逐课/lesson27.py`，也可以直接复制下方代码。仅使用 Python 标准库。

```python
from collections import Counter
from fractions import Fraction
from itertools import product
from math import isclose

def vote(answers):
    counts = Counter(Fraction(x) for x in answers)
    best = max(counts.values())
    winners = [x for x, n in counts.items() if n == best]
    return winners[0] if len(winners) == 1 else None

print("获选答案", vote(["6", "6.0", "12/2", "12", "12"]))
assert vote(["6","12"]) is None
for p in (0.3, 0.5, 0.7):
    mass = 0
    for bits in product((0, 1), repeat=3):
        k = sum(bits)
        if k >= 2:
            mass += p**k*(1-p)**(3-k)
    print(p, "三次投票", round(mass, 3))
    assert isclose(mass, 3*p*p-2*p**3)
```

**运行结果**

```text
获选答案 6
0.3 三次投票 0.216
0.5 三次投票 0.5
0.7 三次投票 0.784
```

**换一组答案**　试试 6、6、12、8、9。票数第一为 6，但它只占五分之二。若产品要求过半才作答，就要加入拒答条件。穷举结果来自概率假设，不能当成某个模型的实测分。

<div id="quiz" markdown="block"></div>

## 自测题

<details markdown="block"><summary>1. 为什么不能只选概率最高的一条解法？</summary>

不同解法可能指向同一个答案。单条最可能的路径和总概率最大的答案可能不同。

</details>

<details markdown="block"><summary>2. 三次生成完全一样，是否能套二项式公式？</summary>

如果三次总是完全相关，就没有独立试验。复制一次结果不会提高正确率。

</details>

<details markdown="block"><summary>3. 若单次正确率为一半，三票提升多少？</summary>

二元独立条件下仍为一半，提升为零。

</details>

<details markdown="block"><summary>4. 为什么要报告总生成词元？</summary>

投票往往使用更多计算。只比较正确率无法判断同一预算下是否划算。

</details>

## 对照原文

- [方法图](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-24)、[CoT](https://arxiv.org/abs/2201.11903)、[零样本 CoT](https://arxiv.org/abs/2205.11916)和[自洽性原论文](https://arxiv.org/abs/2203.11171)。

[第 26 课 · AI 反馈、规则奖励与策略更新的改进](../05-对齐算法/07-AI反馈与策略更新.md) · [第 28 课 · 从思维树到蒙特卡洛树搜索](../06-推理增强/02-树搜索与MCTS.md)
