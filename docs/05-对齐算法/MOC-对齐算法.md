---
title: MOC · 对齐算法
tags:
  - MOC
  - 对齐
  - RLHF
  - DPO
  - GRPO
created: 2026-12-25
---

# 对齐算法（阶段 4 · 7 课）—— 全库重点

[全书目录](../00-导航/学习路线.md)　[奖励模型](../教材/ch14.md) · [PPO](../教材/ch15.md) · [DPO](../教材/ch16.md) · [GRPO](../教材/ch17.md) · [可验证奖励](../教材/ch18.md)

本页沿用原讲义的模块内编号。全书按章阅读，练习按[主课总课号](../00-导航/课程与实验.md)查找。

> **模块目标**：能画清 RLHF 四个模型的输入输出，手推 PPO-Clip、DPO、GRPO 的目标函数，并说清各自取舍。
> **学完能做到**：白板推导 DPO 损失；对比 PPO / DPO / GRPO 的显存、采样与稳定性；解释 R1-Zero 的奖励设计。
> **前置**：阶段 2（SFT）、阶段 3（策略梯度、GAE、重要性采样、TRPO）。
> 对应资料：LLM-RL-Visualized 第 4 部分 `#header-17`–`22`（DPO）、第 7 部分 `#header-67`–`75`（PPO/GRPO）、第 8 部分 `#header-76`–`92`（RLHF/RLAIF）；llm-action「训练优化与对齐」。

## 课程地图

[40 课目录](../00-导航/课程与实验.md) · [第 20 课 · RLHF 与 Bradley–Terry 奖励模型](../05-对齐算法/01-偏好数据与奖励模型.md) · [逐课自测](../复盘/逐课自测.md)

| 课 | 主题 | 状态 | 核心问题 | 要点预告 |
|---|---|---|---|---|
| 01 | [RLHF 全景与奖励模型（Bradley–Terry）](01-偏好数据与奖励模型.md) | ⬜ | 人类偏好如何变成一个可优化的标量奖励？ | RLHF 两阶段式流程（SFT → RM → PPO）；RM 结构（共享底座 + 替换为 Reward Head）；RM 输入输出；预测偏差与对比式负对数似然；偏好数据收集；RM 训练 |
| 02 | [PPO 原理：从 TRPO 到 PPO-Clip](02-PPO裁剪目标.md) | ⬜ | 重要性采样、信任域、clip 为什么能限制更新幅度？ | 重要性采样比率 $r_t(\theta)$；TRPO 的 KL 约束与共轭梯度（了解）；PPO-Penalty vs PPO-Clip；正优势时为何上侧截断，负优势时为何下侧截断；熵正则与价值损失；PPO 伪代码（KL 惩罚、clip、熵、value loss） |
| 03 | [PPO 用于 LLM：四模型、KL 惩罚、Value Head、GAE](03-语言模型的PPO训练.md) | ⬜ | 语言模型的“状态/动作/回合”是什么？KL 怎么逐 token 算？ | 语言模型的 RL 建模（动作=下一个 token、状态=prompt+已生成、回合=一条回答）；四种模型（Actor、Critic、Reward、Reference）的结构与初始化；共享底座 + LoRA 动态组装；双头价值模型 `AutoModelForCausalLMWithValueHead`；逐 token 奖励（KL 惩罚 + 最终 RM 分数）；KL 估计量；GAE 在 token 序列上的计算；PPO 更新过程 |
| 04 | [DPO 与变体：IPO / KTO / ORPO / SimPO](04-DPO与偏好优化.md) | ⬜ | 为什么可以不要奖励模型？β 控制什么？ | 从 KL 正则目标推导闭式最优策略；隐式奖励 $\beta\log(\pi_\theta/\pi_{ref})$；DPO 损失与梯度直觉（优选相对落选的隐式奖励差越小，权重越大）；β 的影响；DPO 训练全景图（策略模型与参考模型）；IPO 平方损失、KTO 二元标签、ORPO 合并 SFT、SimPO 无参考模型 |
| 05 | [GRPO 与 RLOO / ReMax](05-GRPO与组内基线.md) | ⬜ | 去掉 Critic，用什么代替 GAE？ | 同一问题采样 $G$ 条回答；组内标准化优势 $\hat A_i=(r_i-\bar r)/\text{std}(r)$；GRPO 目标（token 级比率 + clip + KL）；RLOO 的留一基线；ReMax 用贪心奖励作基线；与 PPO 的显存对比 |
| 06 | [RLVR 与 DeepSeek-R1 配方](06-可验证奖励与R1.md) | ⬜ | 可验证奖励 + 格式奖励怎么设计？R1-Zero → R1 改了什么？ | RLVR 定义（规则/程序验证的奖励）；DeepSeek-R1-Zero：纯 RL、GRPO、规则奖励（答案正确 + 格式）、无 SFT 冷启动；R1：冷启动 SFT → 推理 RL → 拒绝采样 + SFT → 全场景 RL；R1 蒸馏到小模型；Tülu 3 的 RLVR 配方 |
| 07 | [RLAIF、Constitutional AI、RBR 与 2025–2026 新变体](07-AI反馈与策略更新.md) | ⬜ | AI 反馈如何替代人类反馈？新变体各自修了什么？ | RLAIF 与 RLHF 的区别；Anthropic 宪法 AI（批评-修订 → AI 反馈 RM → RLAIF）；OpenAI RBR（规则奖励用于安全对齐）；DAPO（Clip-Higher、动态采样、token 级损失、过长惩罚）；Dr. GRPO（去长度与 std 归一化偏置）；GSPO（序列级比率）；Kimi k1.5 / VAPO / PRIME 一句话定位 |

## 对齐算法横向对比

RLVR 描述奖励来源，可以与 GRPO 或 PPO 配合。表中取 R1-Zero 风格的 GRPO 搭配规则奖励作例子。模型数量按功能角色估计，权重共享、预计算和规则打分都会改变实际内存占用。

| | RLHF + PPO | DPO | GRPO | RLVR（如 R1-Zero） |
|---|---|---|---|---|
| 数据 | prompt + 在线采样 | 固定偏好对 $(y_w,y_l)$ | prompt + 在线采样一组 $G$ 条 | prompt + 可验证答案 |
| 奖励来源 | 训练好的奖励模型 | 无（隐式奖励） | 奖励模型或规则 | 规则 / 程序验证 |
| 是否在线 | 是 | 否 | 是 | 是 |
| 模型数 | 4（Actor、Critic、Reward、Reference） | 2（策略、参考） | 3（Actor、Reward/规则、Reference） | 2–3（规则奖励不需要模型） |
| 优势估计 | Critic + GAE | — | 组内标准化 | 组内标准化 |
| 优点 | 通用、可优化任意偏好 | 简单稳定、便宜 | 省 Critic、适合可验证任务 | 可对照程序复核，仍可能利用验证器漏洞 |
| 缺点 | 贵、难调、易 reward hacking | 离线、依赖数据质量、易过拟合 | 需要同组可比、长度偏置 | 只适用于有客观对错的任务 |

## 核心公式速记

- RM 损失：$\mathcal{L}_{RM} = -\log\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big)$
- RLHF 目标：$\max_\theta \mathbb{E}\big[r_\phi(x,y)\big] - \beta D_{KL}(\pi_\theta\|\pi_{ref})$
- PPO-Clip：$\min\big(r_t(\theta)\hat A_t,\ \text{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\big)$
- DPO：$-\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)}-\beta\log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\Big)$
- GRPO：$\hat A_i=\frac{r_i-\text{mean}(r)}{\text{std}(r)}$，目标含 token 级 clip 比率与 KL 估计量 $k_3$

> 完整公式见 [数学速查](../00-导航/数学速查.md) 第 4 节。

## 学完自检

- [ ] 画出 RLHF 四模型图，标出每个模型的输入、输出、是否冻结
- [ ] 从 RLHF 目标出发推导 DPO 的闭式最优解与损失
- [ ] 手推 PPO-Clip 的梯度，解释哪些样本的裁剪项变平，以及为什么实际比率仍可能越界
- [ ] 写出 GRPO 的完整目标，指出它和 PPO 的三处不同
- [ ] 说清 R1-Zero 的奖励设计，以及为什么它能“自己学会”长推理
- [ ] 列出 DPO 的四个变体各修了 DPO 的什么毛病

## 资料

- [LLM-RL-Visualized](https://github.com/changyeyu/LLM-RL-Visualized)：第 4 部分 `#header-17`–`22`（DPO）、第 7 部分 `#header-67`–`75`（PPO/GRPO）、第 8 部分 `#header-76`–`92`（RLHF/RLAIF）
- [llm-action](https://github.com/liguodongiot/llm-action)：对齐目录列出 PPO、DPO、ORPO，详细推导见[对应论文](../00-导航/按问题找资料.md)
- [TRL 文档](https://huggingface.co/docs/trl)：DPOTrainer / GRPOTrainer / PPOTrainer 的实现
- 论文清单见 [资料索引](../00-导航/资料索引.md)「对齐算法」一组
- 下一阶段：[推理增强](../06-推理增强/MOC-推理增强.md)
