---
title: 第 30 课 · 推理预算、Best-of-N 与验证器
tags: [推理增强, Best-of-N, pass@k, 验证器]
status: ⬜
created: 2026-12-26
---

# 第 30 课 · 推理预算、Best-of-N 与验证器

**配套教材**　[第 20 章 复杂推理](../教材/ch20.md) · [全书目录](../00-导航/学习路线.md)

[课程目录](../00-导航/课程与实验.md) · [第 30 课代码](../实验/逐课/lesson30.py) · [本阶段](MOC-推理增强.md)

**生成十份答案，其中有一份正确，用户最后能拿到正确的那份吗？**

把系统拆成候选生成和候选选择两部分。前者决定好答案有没有出现，后者决定能不能认出来。Best-of-N 用评分器选最高分。多数投票只比较最终答案频率。若多个候选共享同一种错误，两种策略都可能失败。

为了知道下一笔算力花在哪里，先分别记录候选里是否出现正确结果、被选中的答案是否正确，以及生成与打分各花了多少成本。

## 公式与推导

固定题目，假设各次生成独立且单次正确率为 $p$。全部失败的概率为 $(1-p)^N$，因此

$$
C_N=P(\text{至少一次正确})=1-(1-p)^N,\quad
C_{N+1}-C_N=p(1-p)^N.
$$

若 $p=0.2$，第 1 次贡献 20 个百分点，第 5 次额外贡献约 8.19 个百分点。不同题有不同的 $p$，应逐题计算再平均。

如果选择器只能返回候选之一，令 $s_N$ 表示已有正确候选时选对的条件概率。由乘法公式，最终正确率是 $C_Ns_N$。例如覆盖率 90%、条件选择率 60%，交付正确率只有 54%。

已经生成 $n$ 个候选，已知其中 $c$ 个正确。从中均匀无放回抽 $k$ 个，全错子集数为 $\binom{n-c}{k}$。所以固定候选池的覆盖概率为

$$
1-\frac{\binom{n-c}{k}}{\binom nk}.
$$

这是常用 pass@k 估计的组合形式。它使用正确性标签，无法告诉线上选择器该交付哪一项。

## 图解

```mermaid
flowchart TB
A["固定预算生成候选"] --> B["打分器取最高分"]
A --> C["规范化后投票"]
A --> D["逐一核对真值"]
B --> E["实际选择正确率"]
C --> E
D --> F["候选覆盖率"]
E --> G["检查覆盖与选中之间的差距"]
F --> G
```

同一批候选可用来测试打分、投票和覆盖率。覆盖率需要逐一核对真值，可以作为离线分析中的正确率上限。

## 如何决定是否继续生成

若每条生成成本为 $c_g$，每条独立打分成本为 $c_v$，总预算为 $B$，忽略固定开销时 $N\le\lfloor B/(c_g+c_v)\rfloor$。真实延迟还与并行程度和回答长度有关。候选变多时，错误答案也有更多机会获得偶然的高分。多抽样提高覆盖率，却可能降低选择率。

## 代码实战

对固定的五个候选穷举所有大小为 k 的子集。正确答案是 6，其中有一个错误答案得到全场最高分。比较覆盖率和实际打分选择的结果。

在包含 `实验` 文件夹的目录运行 `python3 -B 实验/逐课/lesson30.py`，也可以直接复制下方代码。仅使用 Python 标准库。

```python
from itertools import combinations
from math import comb, isclose

pool = [(6,0.81), (9,0.97), (6,0.91), (4,0.4), (8,0.6)]
n = len(pool)
c = sum(a == 6 for a, score in pool)
for k in range(1, n+1):
    subsets = list(combinations(pool, k))
    hits = sum(any(a == 6 for a, s in row) for row in subsets)
    correct = sum(max(row, key=lambda x:x[1])[0] == 6 for row in subsets)
    coverage = 1-comb(n-c,k)/comb(n,k)
    assert isclose(hits/len(subsets), coverage)
    assert correct <= hits
    print(k, "覆盖率", round(coverage,3), "选对率", round(correct/len(subsets),3))
```

**运行结果**

```text
1 覆盖率 0.4 选对率 0.4
2 覆盖率 0.7 选对率 0.5
3 覆盖率 0.9 选对率 0.4
4 覆盖率 1.0 选对率 0.2
5 覆盖率 1.0 选对率 0.0
```

**修复实验**　把 9 的分数从 0.97 降到 0.7。此时只要抽到正确答案就会选对，覆盖率与选对率重合。若模型有时生成重复文本，另记去重前后的候选数。

<div id="quiz" markdown="block"></div>

## 自测题

<details markdown="block"><summary>1. 覆盖率 0.8，条件选对率 0.75，最后多少？</summary>

两者相乘得 0.6。前提是只能选现有候选。

</details>

<details markdown="block"><summary>2. 为什么连续复制一条答案不能使用独立抽样公式？</summary>

抽样结果完全相关，复制并没有创造新的成功机会。

</details>

<details markdown="block"><summary>3. 候选池 5 条只有 1 条正确，无放回抽 2 条，覆盖率是多少？</summary>

正确项被选中的概率为五分之二，也可用总共 10 对减去 6 对全错来算。

</details>

<details markdown="block"><summary>4. 覆盖已经接近 1，选对率很低，先改善什么？</summary>

先核对解析、打分器和排序错误。计算可通过更好选择挽回的份额，再决定是否增加候选。

</details>

## 对照原文

- [Best-of-N 图](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-99)、[投票图](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-100)和[重复采样研究](https://arxiv.org/abs/2407.21787)。
- [HumanEval 论文](https://arxiv.org/abs/2107.03374)中核对 pass@k 的估计方式和采样条件。

[第 29 课 · 结果奖励模型与过程奖励模型](../06-推理增强/03-结果与过程奖励.md) · [第 31 课 · 推理蒸馏、拒绝采样微调与 STaR](../06-推理增强/05-推理蒸馏与拒绝采样.md)
