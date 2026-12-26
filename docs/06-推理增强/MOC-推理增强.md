---
title: MOC · 推理增强
tags:
  - MOC
  - 推理
  - CoT
created: 2026-12-25
---

# 推理增强（阶段 5 · 5 课）

[全书目录](../00-导航/学习路线.md)　[生成与解码](../教材/ch19.md) · [复杂推理](../教材/ch20.md)

本页沿用原讲义的模块内编号。全书按章阅读，练习按[主课总课号](../00-导航/课程与实验.md)查找。

> **模块目标**：理解“不训练模型也能变强”（推理时扩展）和“用 RL 训练推理”（阶段 4-06）两条路线如何配合。
> **学完能做到**：区分 ORM 与 PRM；说清 Best-of-N、多数投票、MCTS 各自怎么用奖励模型；解释 R1 蒸馏为什么有效。
> 对应资料：LLM-RL-Visualized 第 5 部分 `#header-23`–`32`（CoT、ToT、GoT）、第 8 部分（RSFT）、第 9 部分 `#header-93`–`101`（CoT 蒸馏、ORM/PRM、MCTS、BoN、多数投票）。

## 课程地图

[40 课目录](../00-导航/课程与实验.md) · [第 27 课 · 思维链提示与自洽性投票](../06-推理增强/01-CoT与自洽性.md) · [逐课自测](../复盘/逐课自测.md)

| 课 | 主题 | 状态 | 核心问题 | 要点预告 |
|---|---|---|---|---|
| 01 | [CoT 与自洽性（Self-Consistency）](01-CoT与自洽性.md) | ⬜ | 为什么“写过程”能提高正确率？ | CoT 与传统问答对比；Few-shot CoT、Zero-shot CoT（Let's think step by step）、Auto-CoT；Self-Consistency：多条推理路径 + 多数投票；CoT 何时有效（算术、常识、符号推理）何时无效 |
| 02 | [搜索式推理：ToT / GoT / MCTS](02-树搜索与MCTS.md) | ⬜ | 树搜索的四个步骤在语言模型里对应什么？ | ToT：思维分解 + 生成/评估 + BFS/DFS；GoT：图结构、合并与聚合；MCTS 四步（选择、扩展、模拟、回传）与 UCT；语言场景的搜索树；AlphaGo Zero 的启示（Elo 5185 vs 3055） |
| 03 | [奖励模型进阶：ORM vs PRM](03-结果与过程奖励.md) | ⬜ | 结果奖励和过程奖励各自的偏差与代价？ | ORM（只对最终结果打分）；PRM（对每一步打分）；步骤级标注（PRM800K）与自动标注（Math-Shepherd）；PRM 的聚合方式（min / last / product）；过程奖励的偏差与奖励黑客；PRIME 的隐式过程奖励 |
| 04 | [推理时扩展：Best-of-N、多数投票、验证器](04-推理预算与Best-of-N.md) | ⬜ | 采样预算如何分配给“生成”与“验证”？ | Best-of-N（BoN）与覆盖率 scaling（Large Language Monkeys）；多数投票；验证器重排序；加权多数投票；测试时计算预算（s1 的 budget forcing）；推理时扩展 vs 训练时 RL |
| 05 | [推理能力蒸馏：R1 蒸馏、拒绝采样微调、STaR](05-推理蒸馏与拒绝采样.md) | ⬜ | 大模型的推理轨迹如何教给小模型？ | 基于 CoT 的知识蒸馏；DeepSeek-R1 蒸馏（用 R1 的 80 万条样本直接 SFT 小模型）；拒绝采样微调 RSFT / RFT；STaR 自举循环（生成 → 过滤 → 微调 → 再生成）；ReST-EM；蒸馏 vs RL 的性价比 |

## 推理时方法对比

| 方法 | 需要什么 | 怎么选答案 | 代价 | 适合 |
|---|---|---|---|---|
| 贪婪 / 低温 CoT | 无 | 直接取 | 1 次生成 | 简单推理 |
| Self-Consistency | 无 | 多数投票 | $k$ 次生成 | 有唯一答案的数学题 |
| Best-of-N | 奖励模型 / 验证器 | 取最高分 | $N$ 次生成 + $N$ 次打分 | 有可靠验证器 |
| 加权多数投票 | PRM | 按步骤分数加权 | 多次生成 + 逐步打分 | 步骤可分步验证 |
| ToT / MCTS | 生成 + 评估函数 | 树搜索 | 几十到上百次调用 | 需要规划与回溯 |
| 推理 RL（阶段 4-06） | 可验证奖励 + 训练算力 | 改权重 | 训练成本高 | 把推理能力“训进”模型 |

## 核心公式速记

- CoT 自洽性：$\hat y = \arg\max_y \sum_{i=1}^{k}\mathbb{1}[y_i = y]$
- BoN：$\hat y = \arg\max_{i\le N} r(x, y_i)$
- MCTS 选择（UCT）：$a^* = \arg\max_a \Big[Q(s,a) + c\sqrt{\frac{\ln N(s)}{N(s,a)}}\Big]$
- PRM 聚合（三种常见方式）：$\text{score} = \min_i r_i$ / $r_{\text{last}}$ / $\prod_i r_i$
- STaR：用当前模型采样推理链 → 保留答案正确的 → 微调 → 重复

## 学完自检

- [ ] 解释 CoT 为什么对多步推理有帮助（计算步数 vs 单次前向深度）
- [ ] 写出 MCTS 四个步骤，并说明语言模型场景下“模拟”是什么
- [ ] 对比 ORM 与 PRM 的数据成本、信用分配与偏差
- [ ] 说清 Best-of-N 的覆盖率随 N 如何变化，什么时候不值得再增加 N
- [ ] 解释 R1 蒸馏为什么“小模型 + 长 CoT 数据”可能胜过“小模型 + 直接 RL”

## 资料

- [LLM-RL-Visualized](https://github.com/changyeyu/LLM-RL-Visualized)：第 5 部分 `#header-23`–`32`、第 8 部分 RSFT、第 9 部分 `#header-93`–`101`
- 论文清单见 [资料索引](../00-导航/资料索引.md)「推理增强」一组
- [DeepSeek-R1 论文](https://arxiv.org/abs/2501.12948) 第 4 节（蒸馏）与第 2–3 节（R1-Zero / R1）
