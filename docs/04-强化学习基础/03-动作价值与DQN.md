---
title: 第 16 课 · Q-learning、SARSA 与 DQN
tags: [强化学习基础, 动作价值, DQN, Double DQN]
status: ⬜
created: 2026-12-26
---

# 第 16 课 · Q-learning、SARSA 与 DQN

**配套教材**　[第 12 章 价值学习](../教材/ch12.md) · [全书目录](../00-导航/学习路线.md)

[课程目录](../00-导航/课程与实验.md) · [第 16 课代码](../实验/逐课/lesson16.py) · [本阶段](MOC-强化学习基础.md)

**如果下一题有一道难但高分的选项，复盘时该把它算进去吗？**

你已执行动作 $a$ 并到达新状态。下一步可以选高分路线，也可能为了探索选择另一个动作。SARSA 把实际选出的下一动作写进目标，Q-learning 用当前估计最好的下一动作。前者评估正在执行的策略，后者可以从探索数据学习贪心目标。

当状态太多、表格装不下时，可以让神经网络输入状态，一次输出每个离散动作的分数。这是理解深度 Q 网络的起点。

## 公式与推导

令 $d$ 表示真正终止。两种目标只差最后取哪项。

$$
y_{\rm SARSA}=r+\gamma(1-d)Q(s',a'),\qquad
y_{\rm Q}=r+\gamma(1-d)\max_b Q(s',b).
$$

把目标暂时看成常数，令 $L=(Q_\theta(s,a)-y)^2/2$。对网络参数求导得到 $(Q_\theta-y)\nabla_\theta Q_\theta$。若每个表格单元就是一个参数，梯度下降正好变成

$$
Q(s,a)\gets Q(s,a)+\alpha[y-Q(s,a)].
$$

**最大值为何会偏高？** 假设两个动作真实值都是 1，估计误差独立地以相同概率取正负 0.2。四种组合中三种的最大值为 1.2，另一种为 0.8。平均最大值为 1.1，高于真实的最大值 1。

## 图解

```mermaid
flowchart TB
A["回放池抽出一条转移"] --> B["在线网络选下一动作"]
A --> C["目标网络给下一状态估值"]
B --> D["按所选动作取一个值"]
C --> D
D --> E["加奖励，构造固定目标"]
A --> F["在线网络估当前动作"]
E --> G["计算误差，更新在线网络"]
F --> G
```

双重 DQN 把选择与估值拆开。回放池里的同一条转移，可以用不同参数构造训练目标。

## 冻结哪一份估计

经典 DQN 随机抽取回放池中的旧经验，减弱相邻样本的相关性。目标网络参数 $\bar\theta$ 周期性复制或缓慢跟随在线网络，避免目标随每次更新剧烈移动。Double DQN 进一步使用

$$
b^*=\arg\max_b Q_\theta(s',b),\qquad
y=r+\gamma(1-d)Q_{\bar\theta}(s',b^*).
$$

两网仍可能相关，偏差不保证完全消除。Dueling DQN 把输出分成状态价值与动作优势，再减去动作优势的均值以固定分解。优先回放提高大误差样本的抽取频率，需考虑采样偏差。词表很大时，逐状态估计所有动作及最大值也更困难。

## 代码实战

先穷举噪声例子，再固定一条转移。网络用两个数组替代，单独检验目标构造。注意目标网络和在线网络对下一步的排名不同。

在包含 `实验` 文件夹的目录运行 `python3 -B 实验/逐课/lesson16.py`，也可以直接复制下方代码。仅使用 Python 标准库。

```python
from itertools import product
from statistics import mean
from math import isclose

pairs = list(product([0.8, 1.2], repeat=2))
bias = mean(max(row) for row in pairs) - 1
assert isclose(bias, 0.1)
print("最大值偏差", round(bias, 2))

online = [3.0, 2.0]
target = [1.0, 2.5]
chosen = max(range(2), key=online.__getitem__)
actual = 1
def backup(v, done=False):
    return 1 + 0.9*(1-int(done))*v

for method, v in [("SARSA", online[actual]), ("Q", max(online)),
                  ("DQN", max(target)), ("Double", target[chosen])]:
    y = backup(v)
    updated = 2 + 0.5*(y-2)
    print(method, "目标", y, "更新后", round(updated, 3))
    assert backup(v, True) == 1
```

**运行结果**

```text
最大值偏差 0.1
SARSA 目标 2.8 更新后 2.4
Q 目标 3.7 更新后 2.85
DQN 目标 3.25 更新后 2.625
Double 目标 1.9 更新后 1.95
```

**改动实验**　把目标网络改成与在线网络完全相同。此时 DQN 和 Double DQN 的目标相同。再把实际动作设为贪心动作，SARSA 和表格 Q-learning 的这一次目标也会相同。一次巧合不能说明整套训练方式相同。

<div id="quiz" markdown="block"></div>

## 自测题

<details markdown="block"><summary>1. Q-learning 的目标用最大值，采样阶段还可以随机探索吗？</summary>

可以。采样行为和学习目标可分开，仍需有充分的数据覆盖。

</details>

<details markdown="block"><summary>2. 为何不能把目标值也当成同一步的可训练输出？</summary>

这里推导的是固定目标下的半梯度更新。若梯度穿过目标，优化的方向会改变。

</details>

<details markdown="block"><summary>3. 抽旧经验能消除所有相关性吗？</summary>

不能。样本仍来自有限的策略和环境。随机抽取主要打散连续时间顺序。

</details>

<details markdown="block"><summary>4. 两个估计误差始终完全相同，上述高估例子还成立吗？</summary>

共同误差均值为零时，这个等真值例子的最大值也无偏。噪声之间的相关性会影响结果。

</details>

## 对照原文

- [DQN 的两种输出](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-51)与[高估图](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-53)。[早期 DQN](https://arxiv.org/abs/1312.5602)和[后续工作](https://www.nature.com/articles/nature14236)分别阅读。
- 比较 [Double DQN](https://arxiv.org/abs/1509.06461)、[Dueling](https://arxiv.org/abs/1511.06581)与[优先回放](https://arxiv.org/abs/1511.05952)修改了哪一步。

[第 15 课 · 贝尔曼方程、蒙特卡洛与时序差分](../04-强化学习基础/02-贝尔曼方程与时序差分.md) · [第 17 课 · 从采样推导策略梯度与 REINFORCE](../04-强化学习基础/04-策略梯度与REINFORCE.md)
