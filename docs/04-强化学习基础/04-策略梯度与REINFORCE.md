---
title: 第 17 课 · 从采样推导策略梯度与 REINFORCE
tags: [强化学习基础, 策略梯度, REINFORCE]
status: ⬜
created: 2026-12-26
---

# 第 17 课 · 从采样推导策略梯度与 REINFORCE

**配套教材**　[第 13 章 策略梯度](../教材/ch13.md) · [全书目录](../00-导航/学习路线.md)

[课程目录](../00-导航/课程与实验.md) · [第 17 课代码](../实验/逐课/lesson17.py) · [本阶段](MOC-强化学习基础.md)

**抽到哪个动作是随机的，怎样对它求导？**

假设模型在交卷和检查之间抽签。我们可以改变检查被抽到的概率。抽签结果虽然跳来跳去，长期平均得分却随这个概率平滑变化。策略梯度就是计算平均得分对控制概率的参数有多敏感。

本课先用两个动作把解析解算出来，再用采样逼近同一个解。这样你可以分辨到底是推导错了，还是抽样次数太少。

## 公式与推导

令检查概率 $p=\sigma(z)$，两种动作的期望回报分别为 2 和 2.6。直接求导就有

$$
J=(1-p)2+p\,2.6,\qquad
\frac{\mathrm dJ}{\mathrm dz}=0.6p(1-p).
$$

当动作很多或回报未知时，无法逐个枚举。对有限回合，先取无折扣总回报 $R(\tau)$。把求和中每项乘并除以轨迹概率，利用 $\nabla\ln P=\nabla P/P$。

$$
\nabla J=\sum_\tau R(\tau)\nabla P_\theta(\tau)
=\mathbb E_{\tau\sim P_\theta}[R(\tau)\nabla\ln P_\theta(\tau)].
$$

轨迹概率是初始状态、各次动作概率和环境转移概率的乘积。假设环境与初始分布不显含策略参数，取对数再求导，只留下 $\sum_t\nabla\ln\pi_\theta(a_t\mid s_t)$。过去奖励不受当前动作影响，可去掉它们，留下从当前步起的回报 $G_t$。若优化从起点折扣的总回报，严格展开还要给各时刻的折扣回报乘 $\gamma^t$。

## 图解

```mermaid
flowchart TB
A["参数决定检查概率"] --> B["抽一次动作"]
B --> C["观察回报"]
B --> D["计算所选动作的对数概率梯度"]
C --> E["回报减去基线"]
D --> F["两项相乘，按批次平均"]
E --> F
F --> G["沿上升方向更新参数"]
```

方框里分清两个量。动作样本用来得到反馈，求导用的是当时选择该动作的对数概率。

## 为什么能减去一条基线

固定状态，对不依赖当前动作的基线 $b(s)$，

$$
\sum_a\pi(a\mid s)b(s)\nabla\ln\pi(a\mid s)
=b(s)\nabla\sum_a\pi(a\mid s)=0.
$$

因此将回报改成 $G_t-b(s_t)$ 不改变期望。用于策略更新时，把这个乘数当作常数。基线选得合适可以减小方差。若它偷偷使用当前动作的结果，就要重新检查这个证明。

二元动作 $a$ 取 1 表示检查。由 $a\ln p+(1-a)\ln(1-p)$ 对 $z$ 求导，得到 $a-p$。这就是程序里的梯度因子。

## 代码实战

把检查的折扣收益 2.6 看作一次选择后的固定得分。先在 $p=0.5$ 时比较两条基线，再用小批次做梯度上升。

在包含 `实验` 文件夹的目录运行 `python3 -B 实验/逐课/lesson17.py`，也可以直接复制下方代码。仅使用 Python 标准库。

```python
from random import Random
from math import exp
from statistics import mean, pvariance

rng = Random(17)
def sample(p, baseline):
    a = int(rng.random() < p)
    score = (2., 2.6)[a]
    return (score-baseline)*(a-p)

for baseline in (0., 2.3):
    g = [sample(0.5, baseline) for _ in range(20000)]
    print("均值、方差", round(mean(g), 4), round(pvariance(g), 4))
    assert abs(mean(g)-0.15) < 0.03

z = 0.
for step in range(80):
    p = 1/(1+exp(-z))
    grad = mean(sample(p, 2.3) for _ in range(32))
    z += 0.5*grad
print("训练后检查概率", round(1/(1+exp(-z)), 4))
assert z > 2
```

**运行结果**

```text
均值、方差 0.16 1.3224
均值、方差 0.15 0.0
训练后检查概率 0.9484
```

**观察边界**　这里基线 2.3 恰好令两个动作的梯度样本都为 0.15。换成随机回报或其他概率后，方差通常不会刚好为零。把 2.6 改成 1.6，预测梯度符号，并同步改掉测试的期望值。

<div id="quiz" markdown="block"></div>

## 自测题

<details markdown="block"><summary>1. 检查概率 0.5 时，解析梯度是多少？</summary>

0.6 乘 0.25，等于 0.15。沿正方向增大参数会提高检查概率。

</details>

<details markdown="block"><summary>2. 若代码调用的是最小化损失的优化器，符号怎样写？</summary>

最小化负的对数概率乘以固定优势。漏掉负号就会降低高优势动作的概率。

</details>

<details markdown="block"><summary>3. 能直接把动作回报本身当基线吗？</summary>

这样每项都为零。它依赖所选动作，上面的零期望证明失效。

</details>

<details markdown="block"><summary>4. 为何接近确定性策略时可能学得慢？</summary>

这里导数含 p 乘以一减 p，接近两端时很小。很少抽到的动作也难获得新的反馈。

</details>

## 对照原文

- [策略梯度图](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-55)和[策略优化讲义](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)可核对轨迹概率的分解。
- [基础策略梯度算法](https://spinningup.openai.com/en/latest/algorithms/vpg.html)中对照批次采样与价值基线。

[第 16 课 · Q-learning、SARSA 与 DQN](../04-强化学习基础/03-动作价值与DQN.md) · [第 18 课 · Actor-Critic、优势函数与 GAE](../04-强化学习基础/05-价值网络与GAE.md)
