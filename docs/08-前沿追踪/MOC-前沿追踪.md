---
title: MOC · 前沿追踪
tags:
  - MOC
  - 前沿
created: 2026-12-25
---

# 前沿追踪（阶段 8 · 持续）

[全书目录](../00-导航/学习路线.md)　[论文复现](../教材/ch26.md)

本页沿用原讲义的模块内编号。全书按章阅读，练习按[主课总课号](../00-导航/课程与实验.md)查找。

> 目标：每月读 2–3 篇新论文，用 [论文精读模板](../模板/论文精读模板.md) 记录；只追和自己当前阶段相关的，不追热点名词。
> 说明：下面的“2025–2026 动态”来自 2026-12-25 的公开检索（[llm-stats 综述](https://llm-stats.com/blog/research/post-training-techniques-2026)、[HF Blog: How frontier models train on outcomes in 2026](https://huggingface.co/blog/sergiopaniego/agentic-rl-2026)、[Awesome-RL-for-LRMs](https://github.com/TsinghuaC3I/Awesome-RL-for-LRMs)）。部分页面的日期元数据不可靠，**以 arXiv 原始页面为准**。

## 2025–2026 的六条主线

### 1. RLVR 成为后训练主力

从 RLHF（偏好奖励）转向 RLVR（可验证奖励）：数学答案匹配、代码单测、格式检查。代表是 DeepSeek-R1 的 R1-Zero——纯 RL、无 SFT 冷启动，模型自己学会写长推理、自我检查与回溯。

### 2. GRPO 的“修补版”家族

原始 GRPO 有几个已知问题，2025 年出现一批修补：

| 工作 | 修了什么 |
|---|---|
| [DAPO](https://arxiv.org/abs/2503.14476) | Clip-Higher 防熵塌缩、动态采样去掉全对/全错组、token 级损失、过长回答惩罚 |
| [Dr. GRPO](https://arxiv.org/abs/2503.20783) | 去掉长度归一化与 std 归一化带来的偏置（偏向长/短回答） |
| [GSPO](https://arxiv.org/abs/2507.18071) | 把重要性比率从 token 级改成序列级，更稳（Qwen 团队） |
| [VAPO](https://arxiv.org/abs/2504.05118) | 重新引入价值模型，面向长 CoT 的 value-based RL |
| [Kimi k1.5](https://arxiv.org/abs/2501.12599) | 长上下文 RL、简洁的奖励设计、多模态联合训练 |
| [PRIME](https://arxiv.org/abs/2502.01456) | 用隐式过程奖励，不需要步骤级标注 |

### 3. Agentic RL：从“答题”到“做事”

2026 年的实践写文描述：前沿模型开始用 GRPO 类算法训练**多轮智能体**（写代码、用终端、浏览网页），奖励来自**结果导向**的组合：LLM-as-a-Judge 评分表（rubric）+ 程序化检查 + 硬性安全门。瓶颈从算法转向**环境与可验证任务**的设计（SWE-bench 类真实仓库任务、Terminal-Bench 等）。

### 4. 高效架构与长上下文

- MoE + MLA 成为开源大模型标配（DeepSeek-V2/V3）。
- 稀疏/线性注意力、Mamba/SSM 继续探索 $O(T^2)$ 之外的路线。
- 长上下文评测（RULER、LongBench）显示“能塞进去”≠“能用好”。

### 5. 推理蒸馏与测试时计算

- R1 蒸馏：用大模型的推理轨迹直接 SFT 小模型，性价比极高。
- 测试时扩展：重复采样（Large Language Monkeys）、预算强制（s1）、过程奖励重排序。

### 6. 评测与安全对齐

- 评测从静态基准走向动态/防污染（LiveCodeBench）与真实任务（SWE-bench、Terminal-Bench）。
- 安全对齐用规则奖励（RBR）与可解释的评分表，减少对单一奖励模型的依赖。

## 论文追踪表

> 每读一篇填一行；详细笔记放到本目录下，命名 `YYYY-MM-简称.md`。

| 日期 | 论文 | 一句话 | 与我当前阶段的关系 | 行动（精读 / 略读 / 跳过） |
|---|---|---|---|---|
| | | | | |

## 每月固定动作

1. 刷 [Hugging Face Daily Papers](https://huggingface.co/papers) 与 [Awesome-RL-for-LRMs](https://github.com/TsinghuaC3I/Awesome-RL-for-LRMs) 的更新。
2. 回看 [LLM-RL-Visualized](https://github.com/changyeyu/LLM-RL-Visualized) 与 [llm-action](https://github.com/liguodongiot/llm-action) 的新增章节。
3. 读 2–3 篇与当前阶段相关的论文，填表并写精读笔记。
4. 把新术语补进 [术语表](../00-导航/术语表.md)，新资料补进 [资料索引](../00-导航/资料索引.md)。
5. 在 [进度追踪](../00-导航/进度追踪.md) 的学习日志里写一段本月总结。
