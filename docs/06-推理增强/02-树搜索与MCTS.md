---
title: 第 28 课 · 从思维树到蒙特卡洛树搜索
tags: [推理增强, ToT, GoT, MCTS]
status: ⬜
created: 2026-12-26
---

# 第 28 课 · 从思维树到蒙特卡洛树搜索

**配套教材**　[第 20 章 复杂推理](../教材/ch20.md) · [全书目录](../00-导航/学习路线.md)

[课程目录](../00-导航/课程与实验.md) · [第 28 课代码](../实验/逐课/lesson28.py) · [本阶段](MOC-推理增强.md)

**只有十次尝试，应该继续打磨当前最好的方案，还是试试没走过的路？**

想用几个数字拼出目标值。先做加法还是乘法，会留下不同的数字集合。一次从头算到尾，出错后只能重来。若保留中间状态，就可以退回到有希望的位置再试。

思维树（ToT）把若干中间步骤作为一次分支，可以按层保留评分最高的几个，也可以先深入再回退。思维图（GoT）允许多条路径合并或相互改写。蒙特卡洛树搜索（MCTS）还会记录各分支被尝试的次数和累计结果，用它们分配后续预算。

## 公式与推导

设父节点访问 $N$ 次，孩子 $i$ 访问 $n_i$ 次，回报和 $W_i$，均值 $Q_i=W_i/n_i$。只选均值容易把偶然成功误判为实力。对有界独立样本，Hoeffding 界给出

$$
P(\mu_i>\bar X_i+b)\le e^{-2n_i b^2}.
$$

令右侧等于 $N^{-2}$，取对数并整理，得到 $b=\sqrt{\ln N/n_i}$。这解释了 UCT 探索项的形状。实用中再乘可调系数 $c$。

$$
i^*=\arg\max_i\left(Q_i+c\sqrt{\frac{\ln N}{n_i}}\right).
$$

未访问孩子优先尝试，避免除以零。若两支均值 0.8、0.6，访问数 20、2，父访问数 22，取 $c=0.5$，两项总分约 1.00、1.22。第二支会先得到机会。树搜索的回报随下游策略变化，上面的独立样本推导只用来解释探索动机。

## 图解

```mermaid
flowchart TB
A["起点，挑分支"] --> B["先加法，已访问 20 次"]
A --> C["先乘法，已访问 2 次"]
C --> D["扩展一个后续操作"]
D --> E["模拟到终点或用价值模型评分"]
E -.-> F["沿路径累加奖励和次数"]
F -.-> A
```

一次迭代先选已有分支，扩展一个新节点，估计结果，再沿访问路径更新统计值。最终交付方案还要单独核验。

## 节点里要保留什么

算术任务可以把剩余数字及可用运算写进状态，用确定性程序生成合法动作。文本规划则要保存已确定的约束和当前方案。两段文字相似，若可用预算或约束不同，就不能合成同一节点。做图搜索还要防止重复绕圈。

下面实现一个两层搜索。叶子分数代表可验证的终局收益，首次遇到新节点时随机模拟剩余一步。所有层都是同一方最大化，所以回传时不翻转符号。

## 代码实战

先预测哪条路径有最高叶子，再看访问数。观察最终建议与探索期间偶尔试错之间的区别。

在包含 `实验` 文件夹的目录运行 `python3 -B 实验/逐课/lesson28.py`，也可以直接复制下方代码。仅使用 Python 标准库。

```python
from collections import defaultdict
from math import log, sqrt
from random import Random

reward = {"AA": 0.6, "AB": 0.4, "BA": 0.2, "BB": 1.0}
visits, total = defaultdict(int), defaultdict(float)
rng = Random(28)
def uct(parent, child):
    n = visits[child]
    return total[child]/n + 0.8*sqrt(log(visits[parent])/n)

for trial in range(120):
    path = [""]
    while len(path[-1]) < 2:
        node = path[-1]
        kids = [node+c for c in "AB"]
        new = [c for c in kids if not visits[c]]
        if new:
            path.append(rng.choice(new))
            break
        path.append(max(kids, key=lambda c: uct(node, c)))
    leaf = path[-1]
    while len(leaf) < 2:
        leaf += rng.choice("AB")
    for node in path:
        visits[node] += 1
        total[node] += reward[leaf]

answer = max(reward, key=visits.get)
print("首步访问次数", visits["A"], visits["B"])
print("叶子访问次数", {s:visits[s] for s in reward})
print("建议", answer)
assert visits[""] == 120 and answer == "BB"
```

**运行结果**

```text
首步访问次数 9 111
叶子访问次数 {'AA': 5, 'AB': 3, 'BA': 4, 'BB': 106}
建议 BB
```

**改动实验**　把探索系数从 0.8 改成 0，并更换随机种子。某个首步若在初次模拟遇到低分，后续可能永远得不到机会。比较不同预算下的失败率，别只保留最好的种子。

<div id="quiz" markdown="block"></div>

## 自测题

<details markdown="block"><summary>1. 模拟时临时经过的叶子为什么未必计入叶子访问数？</summary>

本实现只回传到已经入树的路径，模拟补出的后续动作没有新建节点。

</details>

<details markdown="block"><summary>2. UCT 分数大于 1 是否有问题？</summary>

它包含探索奖励，用于选择分支，取值不受成功概率上限限制。

</details>

<details markdown="block"><summary>3. 何时可以把两个节点合并？</summary>

状态要保留足以决定后续动作、收益和约束的信息。还要正确处理共享节点的统计。

</details>

<details markdown="block"><summary>4. 验证器昂贵时怎样减少花费？</summary>

先筛掉不合法状态，对相同状态缓存验证结果，再把昂贵评估用于少数候选。要检查初筛误删率。

</details>

## 对照原文

- [树搜索四步](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-96)与[语言场景示例](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-98)。对比 [ToT](https://arxiv.org/abs/2305.10601) 和 [GoT](https://arxiv.org/abs/2308.09687) 如何表示中间状态。

[第 27 课 · 思维链提示与自洽性投票](../06-推理增强/01-CoT与自洽性.md) · [第 29 课 · 结果奖励模型与过程奖励模型](../06-推理增强/03-结果与过程奖励.md)
