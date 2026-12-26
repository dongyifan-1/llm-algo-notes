---
title: 第 22 课 · 语言模型的 PPO 训练与逐词元 KL
tags: [对齐算法, RLHF, PPO, KL]
status: ⬜
created: 2026-12-26
---

# 第 22 课 · 语言模型的 PPO 训练与逐词元 KL

**配套教材**　[第 15 章 PPO](../教材/ch15.md) · [全书目录](../00-导航/学习路线.md)

[课程目录](../00-导航/课程与实验.md) · [第 22 课代码](../实验/逐课/lesson22.py) · [本阶段](MOC-对齐算法.md)

**一条回答只得到一个总分，怎么让每个词元获得训练信号？**

设模型先生成「茶」，再生成结束符，打分器给整条回答 1 分。如果只记这一个数，就看不到每步偏离原模型多少，也难以判断这个结果是否超出预期。我们要把整句分数放到最后一步，同时保存每一步的概率与价值估计。

| 角色 | 对同一条回答做什么 | 何时更新 |
|---|---|---|
| 策略 Actor | 生成回答并给出所选词元的对数概率 | PPO 优化时 |
| 参考模型 | 给相同前缀和所选词元打分 | 经典设置中冻结 |
| 奖励模型 | 对问题和完整回答输出偏好分 | 此轮策略训练中冻结 |
| 价值模型 Critic | 在动作发生前预测剩余回报 | 按价值回归损失训练 |

这些是功能角色，可以共享部分权重。另存的旧策略概率用于重要性比率，无需始终额外驻留一整份旧模型。

## 公式与推导

给定提示 $x$，回答 $y$ 的概率是各条件概率的乘积。对策略 $\pi$ 和参考 $q$ 的比值取对数，乘积变成和。

$$
\ln\frac{\pi(y\mid x)}{q(y\mid x)}
=\sum_t\ln\frac{\pi(y_t\mid s_t)}{q(y_t\mid s_t)}.
$$

在策略自己采的回答上取期望，左侧就是序列 KL。对一条旧策略采得的回答，可以先固定

$$
k_t=\ln\pi_{\rm old}(y_t\mid s_t)-\ln q(y_t\mid s_t),\qquad
r_t=-\beta k_t+\mathbf1[t=T]R(x,y).
$$

单次抽样的 $k_t$ 可以为负，完整分布的 KL 才保证非负。以 $\gamma=1$ 求和得到整句分数减去采样的偏离代价。再用第 18 课的 GAE 给各步分配优势，最后用第 21 课的比率 $\pi_\theta/\pi_{\rm old}$ 更新。这两个比值的分母作用不同。

## 图解

```mermaid
flowchart TB
A["旧策略生成回答并存概率"] --> B["与参考模型比较"]
C["整句奖励放在末尾"] --> D["逐位置奖励"]
B --> D
D --> E["GAE 计算优势"]
F["旧价值与终止标记"] --> E
A --> G["当前策略与旧策略之比"]
E --> H["PPO 裁剪目标"]
G --> H
```

一条回答要同时按位置对齐三串数字。图里旧概率同时参与采样时的奖励和更新时的比率。

## 对齐时最容易错一位

输入为提示、茶、结束符。预测茶用提示最后一行的分数，预测结束符用茶所在行。价值头通常把对应的隐藏向量投影成标量，以估计选择动作前的价值。填充位不应拿到终局奖励。若用提前截断的回答，需要事先决定如何计分和自举。

更新时策略项、价值回归项和可选熵项可组合为 $L=-J_{\rm clip}+c_vL_v-c_hH$。若 KL 已经进入奖励，又额外在损失加 KL，应确认这是有意设计并检查系数。

## 代码实战

两步动作的旧概率是 0.6、0.5，参考概率是 0.3、0.5。用系数 0.1、折扣 1 和完整回报，算优势与每步裁剪目标。数组只保存被选中词元的概率。

在包含 `实验` 文件夹的目录运行 `python3 -B 实验/逐课/lesson22.py`，也可以直接复制下方代码。仅使用 Python 标准库。

```python
from math import log, isclose

old = [0.6, 0.5]
ref = [0.3, 0.5]
new = [0.78, 0.45]
values = [0.4, 0.8]
rewards = [-0.1*log(a/b) for a, b in zip(old, ref)]
rewards[-1] += 1.0
returns = [sum(rewards[t:]) for t in range(len(old))]
terms = []
for t, (ret, value) in enumerate(zip(returns, values)):
    adv = ret-value
    ratio = new[t]/old[t]
    term = min(ratio*adv, max(0.8, min(1.2, ratio))*adv)
    terms.append(term)
    print(t, "奖励、优势、比率、目标", [round(v, 4) for v in
                                      (rewards[t], adv, ratio, term)])
assert isclose(returns[0], 1-0.1*log(2))
assert isclose(terms[0], 1.2*(returns[0]-0.4))
print("平均策略目标", round(sum(terms)/len(terms), 4))
```

**运行结果**

```text
0 奖励、优势、比率、目标 [-0.0693, 0.5307, 1.3, 0.6368]
1 奖励、优势、比率、目标 [1.0, 0.2, 0.9, 0.18]
平均策略目标 0.4084
```

**分开改变两项**　先让参考概率与旧概率相同，逐词元代价清零，但比率不变。然后让当前概率与旧概率相同，比率就都是 1。这个算例只计算一批数据的目标，没有拟合神经网络。

<div id="quiz" markdown="block"></div>

## 自测题

<details markdown="block"><summary>1. 为什么第一步奖励为负，优势仍为正？</summary>

它还会收到后面的终局奖励，累计回报高于旧价值估计。

</details>

<details markdown="block"><summary>2. 选中的词在参考模型下概率更高，采样的对数比是什么符号？</summary>

为负。单样本对数比不等于精确 KL。

</details>

<details markdown="block"><summary>3. 奖励应该加在填充后的最后一列吗？</summary>

应加在每条回答定义的最后一个有效动作位置。用有效长度或掩码定位。

</details>

<details markdown="block"><summary>4. 把旧概率错换成参考概率会怎样？</summary>

更新比率不再相对采样策略。即使还未更新，也可能一开始就落在裁剪区外。

</details>

## 对照原文

- [四个模型的合作](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-82)、[价值头](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-84)、[KL 图](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-87)与[训练总图](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-88)。
- [InstructGPT](https://arxiv.org/abs/2203.02155)中对照奖励模型和策略优化的不同训练目标。

[第 21 课 · 从重要性采样到 PPO 裁剪目标](../05-对齐算法/02-PPO裁剪目标.md) · [第 23 课 · 从 KL 正则目标推导 DPO](../05-对齐算法/04-DPO与偏好优化.md)
