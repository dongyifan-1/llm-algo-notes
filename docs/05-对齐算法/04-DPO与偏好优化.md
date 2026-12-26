---
title: 第 23 课 · 从 KL 正则目标推导 DPO
tags: [对齐算法, DPO, IPO, KTO, ORPO, SimPO]
status: ⬜
created: 2026-12-26
---

# 第 23 课 · 从 KL 正则目标推导 DPO

**配套教材**　[第 16 章 DPO](../教材/ch16.md) · [全书目录](../00-导航/学习路线.md)

[课程目录](../00-导航/课程与实验.md) · [第 23 课代码](../实验/逐课/lesson23.py) · [本阶段](MOC-对齐算法.md)

**只有一批成对回答，可不可以直接训练模型更偏向其中一个？**

同一个问题有优选回答 $y_w$ 和落选回答 $y_l$。我们希望策略相对参考模型，更愿意生成优选回答。标准 DPO 在这批固定数据上比较两个完整回答的对数概率，不必在训练的每一步重新生成回答，也不必单独拟合一个标量打分器。

先回想第 20 课。决定偏好概率的是两个奖励的差。这个差恰好可以用策略与参考模型的概率算出来。

## 公式与推导

固定提示，省略 $x$。设参考分布为 $q$，温度系数 $\beta>0$。先假设知道奖励 $r$，在参考分布的支持集上求最佳策略。

$$
\max_{\pi}\sum_y\pi_y\left[r_y-\beta\ln(\pi_y/q_y)\right],
\qquad \sum_y\pi_y=1.
$$

加上拉格朗日项 $\lambda(\sum_y\pi_y-1)$。对 $\pi_y$ 求导得到 $r_y-\beta(\ln(\pi_y/q_y)+1)+\lambda=0$。解出各项并归一化。

$$
\pi_y^*=\frac{q_y e^{r_y/\beta}}{Z},\qquad
Z=\sum_u q_u e^{r_u/\beta},\qquad
r_y=\beta\ln(\pi_y^*/q_y)+\beta\ln Z.
$$

同一个提示下 $\beta\ln Z$ 相同，两个回答相减时抵消。用可训练策略表示这个最优策略族，代入 Bradley–Terry 模型。记 $u_y=\ln\pi_\theta(y\mid x)-\ln q(y\mid x)$。

$$
m=\beta(u_w-u_l),\qquad L=-\ln\sigma(m),\qquad
\frac{\partial L}{\partial(u_w-u_l)}=-\beta\sigma(-m).
$$

优选相对落选越占优势，梯度乘数的绝对值越小。模型仍把落选答案排在前面时，纠正信号较强。固定奖励求最优策略时，较大的 $\beta$ 强化参考约束。固定当前分差看训练梯度时，它还会同时缩放分差和梯度，不能只把它理解成学习率。

## 图解

```mermaid
flowchart TB
A["优选回答"] --> B["策略与参考的对数概率差"]
C["落选回答"] --> D["策略与参考的对数概率差"]
B --> E["优选差值减落选差值"]
D --> E
E --> F["乘 beta 后做二分类损失"]
F --> G["只更新策略"]
```

先在同一个回答上比较两个模型，再把两条回答的结果相减。方向颠倒会把训练偏好也颠倒。

## 看代码时要找的四个区别

标准 DPO 对回答词元的条件对数概率求和，提示只作为条件。必须保证两条回答用同一提示和模板。若两条回答长度明显不同，检查截断与长度分布。

| 变体 | 读论文时抓住的改动 |
|---|---|
| [IPO](https://arxiv.org/abs/2310.12036) | 用有限的目标差距构造平方损失 |
| [KTO](https://arxiv.org/abs/2402.01306) | 允许分别使用可取与不可取的单条反馈 |
| [ORPO](https://arxiv.org/abs/2403.07691) | 把优选答案监督项与基于赔率比的偏好项结合 |
| [SimPO](https://arxiv.org/abs/2405.14734) | 使用平均对数概率与目标间隔，省去独立参考模型 |

这些方法的数据要求和分数定义不同。直接比较未归一化的训练损失没有共同尺度。

## 代码实战

把回答空间暂时压缩到两条，令 $z$ 为优选相对落选的对数赔率。参考赔率为 1。此时 $u_w-u_l=z$。手写梯度下降，并用数值导数核对符号。

在包含 `实验` 文件夹的目录运行 `python3 -B 实验/逐课/lesson23.py`，也可以直接复制下方代码。仅使用 Python 标准库。

```python
from math import exp, log1p, isclose

beta, ref = 0.5, 0.0
def loss(z):
    t = -beta*(z-ref)
    return max(0, t)+log1p(exp(-abs(t)))

z = 0.0
assert isclose(loss(z), log1p(1))
for step in range(21):
    grad = -beta/(1+exp(beta*(z-ref)))
    h = 1e-5
    assert isclose(grad, (loss(z+h)-loss(z-h))/(2*h), abs_tol=1e-8)
    if step in (0, 1, 5, 20):
        print(step, "优选生成概率", round(1/(1+exp(-z)),4),
              "损失", round(loss(z),4), "梯度", round(grad,4))
    z -= 0.5*grad
assert loss(z) < loss(ref)
```

**运行结果**

```text
0 优选生成概率 0.5 损失 0.6931 梯度 -0.25
1 优选生成概率 0.5312 损失 0.6624 梯度 -0.2422
5 优选生成概率 0.6427 损失 0.5571 梯度 -0.2136
20 优选生成概率 0.87 损失 0.3269 梯度 -0.1394
```

**换一个参考模型**　把 `ref` 与初始 `z` 都改成 2。初始生成概率很高，偏好损失仍是 $\ln2$，因为相对参考还没有改善。程序输出的生成概率是 $\sigma(z)$，偏好模型给出的胜率则是 $\sigma(\beta(z-\mathrm{ref}))$。

<div id="quiz" markdown="block"></div>

## 自测题

<details markdown="block"><summary>1. 为什么只能消掉同一提示下的归一化常数？</summary>

不同提示的候选分布和奖励可能不同，配分函数也会改变。

</details>

<details markdown="block"><summary>2. 策略与参考相同，单对损失是多少？</summary>

两项对数比都为零，预测偏好概率为二分之一，损失等于 ln 2。

</details>

<details markdown="block"><summary>3. 优选答案本身概率下降，DPO 损失还能变小吗？</summary>

在多候选空间中可以。若落选下降得更多，二者的相对差距仍可能扩大。要另查优选似然和生成质量。

</details>

<details markdown="block"><summary>4. 只缓存参考模型的两个回答分数可以吗？</summary>

参考冻结且样本、模板、分词与掩码不变时可以。任何一项改变后都应重新计算。

</details>

## 对照原文

- [架构对照](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-17)、[DPO 图](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-19)与[参数作用](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-21)。
- [DPO 原论文第 4 节](https://arxiv.org/abs/2305.18290)中逐行对照最优策略、隐式奖励与梯度。

[第 22 课 · 语言模型的 PPO 训练与逐词元 KL](../05-对齐算法/03-语言模型的PPO训练.md) · [第 24 课 · GRPO、RLOO 与 ReMax 的优势估计](../05-对齐算法/05-GRPO与组内基线.md)
