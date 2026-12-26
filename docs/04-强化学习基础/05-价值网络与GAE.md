---
title: 第 18 课 · Actor-Critic、优势函数与 GAE
tags: [强化学习基础, Actor-Critic, GAE]
status: ⬜
created: 2026-12-26
---

# 第 18 课 · Actor-Critic、优势函数与 GAE

**配套教材**　[第 13 章 策略梯度](../教材/ch13.md) · [全书目录](../00-导航/学习路线.md)

[课程目录](../00-导航/课程与实验.md) · [第 18 课代码](../实验/逐课/lesson18.py) · [本阶段](MOC-强化学习基础.md)

**一道题写了三步，最后答对了。哪一步比预期更好？**

给每一步相同的最终分数容易把运气也当成能力。Actor 负责选动作，Critic 根据当前状态预测还会得到多少回报。拿实际进展和估计作比较，就能衡量动作带来了多少意外收益。

一个极端只相信眼前一步和下一状态估计，另一个极端等到回合结束。广义优势估计（GAE）让我们在两者之间连续调整。

## 公式与推导

定义一步残差 $\delta_t=r_t+\gamma V_{t+1}-V_t$。把两步回报减去当前价值，再加上并减去 $\gamma V_{t+1}$，得到

$$
r_t+\gamma r_{t+1}+\gamma^2V_{t+2}-V_t
=\delta_t+\gamma\delta_{t+1}.
$$

同理，$n$ 步优势等于前 $n$ 个残差的折扣和。用第 15 课的几何权重混合不同步数。第 $l$ 个残差出现在所有长度至少为 $l+1$ 的项里，尾部权重之和为 $\lambda^l$。因此

$$
\widehat A_t=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}
=\delta_t+\gamma\lambda\widehat A_{t+1}.
$$

真正终止时，下一状态价值和后续优势都取零。$\lambda=0$ 只保留一步残差。$\lambda=1$ 时中间价值相消，完整回合得到 $G_t-V_t$。价值估计不准时，更多依赖它可能增加偏差。

## 图解

```mermaid
flowchart TB
A["状态"] --> B["Actor 选动作"]
A --> C["Critic 估价值"]
B --> D["奖励与下一状态"]
C --> E["计算每步残差"]
D --> E
E --> F["倒序累加得到优势"]
F --> G["更新所选动作的对数概率"]
F --> H["优势加旧价值作为回归目标"]
H --> I["拟合 Critic"]
```

实线显示更新对象。优势进入策略损失时固定其数值，避免策略损失经这个乘数反向更新价值估计。

## 手算一个短回合

奖励为 $(0,0,1)$，旧价值为 $(0.4,0.5,0.8)$，折扣为 1。三个残差是 $(0.1,0.3,0.2)$。取 $\lambda=0.5$，从最后往前算，得到 $0.2$、$0.4$、$0.3$。按时间正序排列，首步优势是 0.3。对应的首步价值训练目标为 $0.4+0.3=0.7$。

批量处理独立回答时，不能让下一条回答的奖励倒流到上一条。采集截断和任务终止还要分开处理。截断时可能需要自举，但跨不同回合的残差累加依然要停止。

## 代码实战

下面把两个独立回合拼在一个数组中。最后一项有很高奖励，检查第一回合的三个优势有没有被改变。

在包含 `实验` 文件夹的目录运行 `python3 -B 实验/逐课/lesson18.py`，也可以直接复制下方代码。仅使用 Python 标准库。

```python
from math import isclose

def gae(rewards, values, done, lam, gamma=1.0):
    assert len(values) == len(rewards)+1 and len(done) == len(rewards)
    adv = [0.0]*len(rewards)
    future = 0.0
    for t in reversed(range(len(rewards))):
        keep = 1-int(done[t])
        delta = rewards[t]+gamma*keep*values[t+1]-values[t]
        future = delta+gamma*lam*keep*future
        adv[t] = future
    return adv

for lam in (0., 0.5, 1.):
    a = gae([0,0,1,9], [0.4,0.5,0.8,2,0], [0,0,1,1], lam)
    print(lam, [round(v, 3) for v in a])
    assert isclose(a[2], 0.2)
assert isclose(a[0], 0.6)
```

**运行结果**

```text
0.0 [0.1, 0.3, 0.2, 7.0]
0.5 [0.3, 0.4, 0.2, 7.0]
1.0 [0.6, 0.5, 0.2, 7.0]
```

**定位错误**　把第三个终止标记改为 0。程序会把第二个回合的起始价值 2 当作合法的未来价值，断言随即失败。这个例子假设每一段都以真实终止结束，另有截断时要分别传入自举值和连续性标记。

<div id="quiz" markdown="block"></div>

## 自测题

<details markdown="block"><summary>1. 为什么倒序算比逐项展开快？</summary>

每一步都复用下一步的结果。单次反向扫描只需线性时间。

</details>

<details markdown="block"><summary>2. 若 λ 为 0，远期奖励完全不起作用吗？</summary>

下一状态的价值估计仍可能包含远期奖励，只是本次不再累加后续残差。

</details>

<details markdown="block"><summary>3. 首步回报是 1，首步优势一定为正吗？</summary>

若旧价值大于 1，在完整回报减旧价值的计算中优势为负。

</details>

<details markdown="block"><summary>4. Actor 与 Critic 能共用特征吗？</summary>

可以。两种目标训练不同输出头，共享部分可能同时受两种梯度影响。要控制损失权重和梯度路径。

</details>

## 对照原文

- [Actor-Critic](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-64)、[基线](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-65)和[GAE 图](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-66)适合标注每个时间下标。
- [GAE 原论文](https://arxiv.org/abs/1506.02438)中对照多步优势的加权展开。

[第 17 课 · 从采样推导策略梯度与 REINFORCE](../04-强化学习基础/04-策略梯度与REINFORCE.md) · [第 19 课 · 连续动作中的 DPG、DDPG、TD3 与 SAC](../04-强化学习基础/06-连续动作与离策略学习.md)
