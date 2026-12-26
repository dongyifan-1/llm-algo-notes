---
title: MOC · 预训练与微调
tags:
  - MOC
  - 预训练
  - 微调
created: 2026-12-25
---

# 预训练与微调（阶段 2 · 5 课）

[全书目录](../00-导航/学习路线.md)　[预训练](../教材/ch08.md) · [监督微调](../教材/ch09.md) · [LoRA 与 PEFT](../教材/ch10.md)

本页沿用原讲义的模块内编号。全书按章阅读，练习按[主课总课号](../00-导航/课程与实验.md)查找。

> **模块目标**：说清预训练 → SFT 的数据流与损失函数；能选对微调方法并解释 LoRA 的每个细节。
> **学完能做到**：手推 SFT 交叉熵与 packing 的 mask 构造；手写 LoRA 层并合并权重；解释 QLoRA 的显存账。
> 对应资料：LLM-RL-Visualized 第 2 部分（训练流程）、第 3 部分 `#header-9`–`16`（SFT）；llm-action「LLM训练 · 微调技术原理 / 微调实战」「LLM数据工程」「LLM压缩 · 知识蒸馏」。

[动手算标签和损失](实验-标签和损失.md) · [本阶段原图与源码](../00-导航/按问题找资料.md)

## 课程地图

[40 课目录](../00-导航/课程与实验.md) · [第 9 课 · 预训练目标与缩放定律](../03-预训练与微调/01-预训练目标与缩放定律.md) · [逐课自测](../复盘/逐课自测.md)

| 课 | 主题 | 状态 | 核心问题 | 要点预告 |
|---|---|---|---|---|
| 01 | [预训练：目标、三阶段与 Scaling Law](01-预训练目标与缩放定律.md) | ⬜ | 下一个 token 预测为什么能学出能力？ | 自回归分解；预训练三阶段（初期 / 长上下文中期 / 退火）；数据配比与课程学习；Scaling Law 与 Chinchilla（token ≈ 20×参数）；Scaling Law 的局限 |
| 02 | [SFT：交叉熵损失、数据打包 Packing、指令数据](02-SFT与数据拼接.md) | ⬜ | 何时只在回答位置计算损失？Packing 怎么重置位置？ | `labels` 把 prompt 置为 -100；loss mask；packing 时重置 position ids 与 block-diagonal 注意力掩码；指令数据来源与质量；多轮对话模板 |
| 03 | [PEFT 家族：BitFit / Prompt / Prefix / P-Tuning v2 / Adapter](03-参数高效微调.md) | ⬜ | 冻结主干、只训少量参数有哪几种思路？ | 加参数（Adapter、Prefix）、加输入（Prompt/P-Tuning）、选参数（BitFit）；各自参数量、推理延迟、适用场景 |
| 04 | [LoRA 家族：LoRA / AdaLoRA / QLoRA / DoRA](04-LoRA与量化微调.md) | ⬜ | 低秩分解为什么有效？A/B 怎么初始化？α/r 是什么？ | $W_0+\frac{\alpha}{r}BA$；A 随机、B 零初始化；r、α、target_modules 怎么选；合并权重；QLoRA 的 NF4 + 双重量化 + 分页优化器；DoRA 幅度-方向分解；AdaLoRA 动态秩 |
| 05 | [数据工程与知识蒸馏基础](05-数据配比与蒸馏.md) | ⬜ | 数据怎么选、怎么配？蒸馏有哪几种？ | 预训练语料流程（收集、去重、过滤、选择、组合）；LESS / DEITA / MoDS / IFD 等数据筛选；响应蒸馏 vs logit 蒸馏；MiniLLM 反向 KL、GKD；灾难性遗忘 |

## 核心公式速记

- 自回归损失为 $\mathcal{L} = -\frac{1}{|I|}\sum_{t \in I}\log p_\theta(y_t \mid y_{<t},x)$。集合 $I$ 包含有效目标，预训练常用全文，SFT 可只用回答。
- LoRA：$h = W_0x + \frac{\alpha}{r}BAx$，$B\in\mathbb{R}^{d\times r}$ 初始化为 0，$A\in\mathbb{R}^{r\times k}$ 高斯初始化；合并 $W = W_0 + \frac{\alpha}{r}BA$
- 可训练参数量：每层 $r(d_{in}+d_{out})$，远小于 $d_{in}d_{out}$
- Chinchilla：算力最优时 $D \approx 20N$（token 数 ≈ 20 × 参数量）
- 蒸馏示例取温度 1，$\mathcal{L}=(1-\lambda)\mathrm{CE}(p_{\rm teacher},p_\theta)+\lambda\mathrm{CE}(y_{\rm true},p_\theta)$。第一个参数是目标，第二个是学生分布。MiniLLM 使用反向 KL $D_{KL}(p_\theta\|p_{\rm teacher})$。

## 学完自检

- [ ] 写出 SFT 的 loss 并说明哪些位置被 mask
- [ ] 画出 packing 后的注意力掩码（块对角）与 position ids（每条样本从 0 重新编号）
- [ ] 对比 5 种 PEFT 方法的参数量、推理延迟、是否可合并
- [ ] 手写 LoRA 层并合并进原权重；解释 r、α、target_modules 的影响
- [ ] 说清 QLoRA 为什么能在单张 24GB 卡上微调 33B 模型
- [ ] 区分响应蒸馏与 logit 蒸馏，说出各自适用场景

## 资料

- [LLM-RL-Visualized](https://github.com/changyeyu/LLM-RL-Visualized)：第 3 部分 `#header-9`–`16`（微调分类、LoRA 上下两图、Prefix-Tuning、TokenID、SFT 交叉熵、指令数据、Packing）、第 2 部分 训练流程、第 10 部分 传统知识蒸馏
- [llm-action](https://github.com/liguodongiot/llm-action)：微调技术原理（7 篇）、微调实战（8 篇 + bitsandbytes）、LLM数据工程、LLM压缩·知识蒸馏
- 论文清单见 [资料索引](../00-导航/资料索引.md)「预训练与微调」一组
