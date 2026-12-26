---
title: MOC · 强化学习基础
tags:
  - MOC
  - 强化学习
created: 2026-12-25
---

# 强化学习基础（阶段 3 · 6 课）

[全书目录](../00-导航/学习路线.md)　[决策与回报](../教材/ch11.md) · [价值学习](../教材/ch12.md) · [策略梯度](../教材/ch13.md)

本页沿用原讲义的模块内编号。全书按章阅读，练习按[主课总课号](../00-导航/课程与实验.md)查找。

> **模块目标**：把 RL 的基本语言（MDP、回报、价值、优势、策略梯度）变成肌肉记忆——这是理解 PPO / GRPO / DPO 的地基。
> **学完能做到**：手推 REINFORCE 与 GAE，解释同策略与离策略学习的区别，写出一个能从采样中学习的策略。可选挑战是把它用于 CartPole。
> **为什么 LLM 学习者也要学**：PPO 的 clip、GAE 的优势估计、重要性采样、KL 约束、Actor-Critic 的四个模型，全部来自这里。跳过 RL 基础直接看 RLHF，只能背流程图。
> 对应资料：LLM-RL-Visualized 第 6 部分 `#header-33`–`63`（RL 基础）、第 7 部分 `#header-64`–`75`（策略优化架构）；第 1 部分《策略梯度（PPO&GRPO 等）之根基》PDF 与 RL 算法图谱 PDF。

## 课程地图

[40 课目录](../00-导航/课程与实验.md) · [第 14 课 · 马尔可夫决策、回报与价值函数](../04-强化学习基础/01-马尔可夫决策与价值.md) · [逐课自测](../复盘/逐课自测.md)

| 课 | 主题 | 状态 | 核心问题 | 要点预告 |
|---|---|---|---|---|
| 01 | [MDP、回报与价值函数](01-马尔可夫决策与价值.md) | ⬜ | 状态、动作、策略、回报、$V^\pi$、$Q^\pi$、优势各是什么？ | 马尔可夫链 vs MDP；$G_t=\sum\gamma^k r_{t+k}$；反向迭代算 $G_t$；$V^\pi$ 与 $Q^\pi$ 的定义与关系；$A^\pi=Q^\pi-V^\pi$；奖励 / 回报 / 价值三者的区别 |
| 02 | [贝尔曼方程、蒙特卡洛与 TD](02-贝尔曼方程与时序差分.md) | ⬜ | 怎么估计价值？MC 和 TD 差在哪？ | 贝尔曼期望/最优方程；MC 用整条轨迹回报、无偏高方差；TD(0) 自举、有偏低方差；TD 误差 $\delta_t$；多步 TD 与 TD(λ)；MC/TD/DP/穷举搜索的关系；策略评估与控制 |
| 03 | [值函数方法：Q-learning / SARSA / DQN 家族](03-动作价值与DQN.md) | ⬜ | 为什么 DQN 要经验回放和目标网络？高估问题是什么？ | on-policy（SARSA）vs off-policy（Q-learning）；$\epsilon$-贪婪与动态 $\epsilon$；DQN 两种输入输出结构；经验回放、目标网络；高估与“狗追尾巴”；Double DQN、Dueling、优先回放 |
| 04 | [策略梯度与 REINFORCE](04-策略梯度与REINFORCE.md) | ⬜ | 为什么可以对“采样”求梯度？基线为什么不改变期望？ | 对数导数技巧；策略梯度定理；REINFORCE 算法；基线降低方差；确定性 vs 随机性策略；Value-Based vs Policy-Based |
| 05 | [Actor-Critic、优势函数与 GAE](05-价值网络与GAE.md) | ⬜ | 偏差-方差怎么权衡？GAE 的 γ 和 λ 各管什么？ | Actor 学策略、Critic 学价值；优势函数；TD 优势与 MC 优势；GAE 公式与反向递推、numpy 伪代码；TRPO 的直觉（信赖域）；从 AC 到 PPO 的演进 |
| 06 | [连续控制与离策略：DPG / DDPG / TD3 / SAC](06-连续动作与离策略学习.md) | ⬜ | 确定性策略怎么求梯度？双 Q 和延迟更新解决什么？ | DPG；DDPG 的四个网络（Actor、Critic 及各自目标网络）；TD3 三招（截断双 Q、延迟更新、目标策略平滑）；SAC 最大熵；模仿学习 IL / 行为克隆 BC / 逆向 RL（选学）；MARL / MADDPG（选学） |

## 核心公式速记

- 回报：$G_t = \sum_{k=0}^{T-t-1}\gamma^k r_{t+k}$
- 贝尔曼期望：$V^\pi(s)=\sum_a\pi(a|s)\big[r(s,a)+\gamma\sum_{s'}P(s'|s,a)V^\pi(s')\big]$
- TD 误差：$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$
- GAE：$\hat A_t = \delta_t + \gamma\lambda\hat A_{t+1}$（$\lambda=0$ 退化为一步 TD，$\lambda=1$ 退化为 MC）
- 策略梯度：$\nabla_\theta J = \mathbb{E}[\nabla_\theta\log\pi_\theta(a|s)\,\Psi]$，$\Psi$ 可取 $G_t$、$Q^\pi$、$A^\pi$、$\delta_t$、GAE
- Q-learning：$Q(s,a)\leftarrow Q(s,a)+\alpha\big[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\big]$

## 学完自检

- [ ] 用自己的话解释 on-policy 与 off-policy，各举一个算法
- [ ] 手推 REINFORCE 的梯度，并证明基线不变性
- [ ] 手推 GAE 从求和式到递推式，说出 $\lambda$ 的作用
- [ ] 画出 DQN 和 DDPG 的网络结构图，说出每个网络的作用
- [ ] 写出一个 50 行的 REINFORCE 解 CartPole（可选：用 Gymnasium）

## 资料

- [LLM-RL-Visualized](https://github.com/changyeyu/LLM-RL-Visualized) 第 6 部分 `#header-33`–`63`、第 7 部分 `#header-64`–`75`；第 1 部分 RL 算法图谱 PDF、策略梯度 PDF
- [Sutton & Barto, Reinforcement Learning (2nd ed.)](http://incompleteideas.net/book/the-book-2nd.html)：第 3–6 章、第 13 章
- [OpenAI Spinning Up](https://spinningup.openai.com/)：RL 入门 + 各算法代码
- [Berkeley CS285](https://rail.eecs.berkeley.edu/deeprlcourse/) / [David Silver 课程](https://www.davidsilver.uk/teaching/)
- 论文清单见 [资料索引](../00-导航/资料索引.md)「强化学习基础」一组
- 下一阶段：[对齐算法](../05-对齐算法/MOC-对齐算法.md)
