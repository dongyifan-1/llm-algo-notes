---
title: MOC · 工程与效率
tags:
  - MOC
  - 工程
  - 推理优化
  - 量化
created: 2026-12-25
---

# 工程与效率（阶段 6 · 6 课）

[全书目录](../00-导航/学习路线.md)　[训练优化](../教材/ch21.md) · [分布式训练](../教材/ch22.md) · [推理与部署](../教材/ch23.md)

本页沿用原讲义的模块内编号。全书按章阅读，练习按[主课总课号](../00-导航/课程与实验.md)查找。

> **模块目标**：理解“同样的算法为什么能跑得动、跑得快、跑得省”。
> **学完能做到**：估算训练显存（参数 + 梯度 + 优化器状态 + 激活）；解释 PagedAttention 与投机解码为什么快；说出 GPTQ / AWQ / SmoothQuant / LLM.int8() 的区别。
> **建议**：偏工程，可在阶段 4 之后按需穿插。主要资料来自 llm-action；原理部分对照 LLM-RL-Visualized 第 10 部分。

## 课程地图

[40 课目录](../00-导航/课程与实验.md) · [第 32 课 · 数值格式、舍入误差与混合精度](../07-工程与效率/01-数值格式与混合精度.md) · [逐课自测](../复盘/逐课自测.md)

| 课 | 主题 | 状态 | 核心问题 | 要点预告 |
|---|---|---|---|---|
| 01 | [数值格式与混合精度](01-数值格式与混合精度.md) | ⬜ | FP32 / TF32 / BF16 / FP16 / FP8 / INT8 / INT4 的取舍 | 浮点位布局（符号/指数/尾数）；BF16 范围大、FP16 精度高；混合精度训练 + loss scaling；FP8 E4M3/E5M2；量化基本概念（对称/非对称、per-tensor/per-channel/per-group） |
| 02 | [显存与计算优化：梯度累积、激活重计算、FlashAttention](02-梯度累积与FlashAttention.md) | ⬜ | 用时间换空间；IO-aware 的注意力 | 训练显存构成（参数、梯度、优化器状态、激活）；梯度累积模拟大 batch；Gradient Checkpointing 与全量重计算；FlashAttention 分块 + 在线 softmax，不落盘 $T\times T$ 矩阵；FlashAttention-2 的改进 |
| 03 | [分布式并行：DP / TP / PP / SP / EP 与 ZeRO / FSDP](03-分布式并行与ZeRO.md) | ⬜ | 3D 并行怎么切？ZeRO 三阶段各切什么？ | 数据并行；张量并行（Megatron 按行/列切矩阵乘）；流水线并行（GPipe、1F1B、micro-batch）；序列并行；专家并行；ZeRO-1/2/3 与 FSDP；通信量估算；Megatron-DeepSpeed 组合；MoE 并行 |
| 04 | [推理优化 I：KV Cache、PagedAttention、Continuous Batching、Chunked Prefill](04-推理缓存与批处理.md) | ⬜ | 显存碎片与批处理调度 | Prefill vs Decode（计算密集 vs 显存带宽密集）；KV Cache 显存与碎片；PagedAttention（分页、块表、按需分配）；Continuous Batching；Chunked Prefill；Prefix Caching / RadixAttention；vLLM、SGLang |
| 05 | [推理优化 II：投机解码、Flash Decoding、MoE 推理](05-投机解码与并行推理.md) | ⬜ | 解码阶段是显存带宽瓶颈，怎么破？ | 投机解码回顾（见 [第 3 课](../02-大模型基础/02-生成与解码策略.md)）；Flash Decoding（沿 KV 维度并行）；MoE 推理的负载不均与专家卸载；Offload；KV Cache 量化（KIVI） |
| 06 | [模型压缩：量化、剪枝、蒸馏](06-量化剪枝与蒸馏.md) | ⬜ | 训练后量化怎么做？剪枝剪什么？蒸馏怎么选损失？ | 量化：LLM.int8()（离群值混合精度）、GPTQ（逐层二阶误差补偿）、AWQ（保护显著通道）、SmoothQuant（激活难度迁移到权重）、FP8/FP4、QuaRot；剪枝：SparseGPT / Wanda（非结构化）、LLM-Pruner / SliceGPT（结构化）；蒸馏：logit 蒸馏、响应蒸馏、MiniLLM（反向 KL）、GKD |

## 关键速查表

### 数值格式

| 格式 | 位数（符号/指数/尾数） | 字节 | 特点 |
|---|---|---|---|
| FP32 | 1 / 8 / 23 | 4 | 训练主权重与优化器状态 |
| TF32 | 1 / 8 / 10 | 4（存储） | Ampere 起张量核加速，精度接近 FP32 |
| BF16 | 1 / 8 / 7 | 2 | 范围与 FP32 相同，训练首选 |
| FP16 | 1 / 5 / 10 | 2 | 精度高但范围小，需要 loss scaling |
| FP8 E4M3 | 1 / 4 / 3 | 1 | 精度优先，适合前向/权重 |
| FP8 E5M2 | 1 / 5 / 2 | 1 | 范围优先，适合梯度 |
| INT8 | 8 位整数 | 1 | 量化推理常用，需 scale |
| INT4 / NF4 | 4 位整数 / 正态浮点 | 0.5 | QLoRA、权重量化 |

### 训练显存（Adam 混合精度，每参数）

| 项目 | 字节 |
|---|---|
| BF16 参数 | 2 |
| BF16 梯度 | 2 |
| FP32 主权重 | 4 |
| Adam 一阶矩 $m$ | 4 |
| Adam 二阶矩 $v$ | 4 |
| **合计** | **16** |

- 7B ≈ 112 GB（不含激活）→ 必须分片。
- ZeRO-1：切优化器状态（12 B/参数）；ZeRO-2：再切梯度（+2）；ZeRO-3 / FSDP：再切参数（+2）。

### 并行方式

| 方式 | 切什么 | 通信 | 适用 |
|---|---|---|---|
| DP | 数据（每卡完整模型） | 梯度 all-reduce | 模型放得下单卡 |
| TP | 单层内的权重矩阵 | all-reduce（每层） | 单机多卡、层内显存不够 |
| PP | 按层切分到不同卡 | 点对点传激活 | 跨机、层数多 |
| SP | 序列维度 | 配合 TP / Ring Attention | 长序列 |
| EP | MoE 专家 | all-to-all | MoE 模型 |
| ZeRO / FSDP | 优化器状态 / 梯度 / 参数 | 分片通信 | 通用，省显存 |

### 模型压缩

| 方法 | 类型 | 一句话 |
|---|---|---|
| LLM.int8() | 训练后量化 W8A8 | 离群值用 FP16 单独算，其余 INT8 |
| GPTQ | 训练后量化（仅权重，2–4 bit） | 逐层用 Hessian 近似做误差补偿 |
| AWQ | 训练后量化（仅权重，4 bit） | 按激活大小保护 1% 显著权重通道 |
| SmoothQuant | 训练后量化 W8A8 | 把激活的量化难度平滑迁移到权重 |
| KIVI | KV Cache 量化 | K 按通道、V 按 token 量化到 2 bit |
| SparseGPT | 非结构化剪枝 | 一次性剪 50%+，少量校准 |
| Wanda | 非结构化剪枝 | 按 $\|W\|\cdot\|X\|$ 打分，无需重训 |
| LLM-Pruner | 结构化剪枝 | 按梯度重要性剪通道/层 |
| SliceGPT | 结构化剪枝 | 用旋转矩阵让权重稀疏，直接删行/列降维 |
| MiniLLM | 蒸馏 | 反向 KL，缓解学生模型过度生成 |
| GKD | 蒸馏 | 在模型自己生成的数据上蒸馏 |

## 学完自检

- [ ] 估算 7B 模型 Adam 混合精度训练的显存（112 GB）并说出 ZeRO 各阶段省了多少
- [ ] 解释张量并行和流水线并行的区别，画出 Megatron 的 MLP 按列/按行切分
- [ ] 解释 PagedAttention 如何消除 KV Cache 碎片
- [ ] 说清投机解码、Flash Decoding、Continuous Batching 各自解决什么问题
- [ ] 对比 GPTQ、AWQ、SmoothQuant、LLM.int8() 的适用场景
- [ ] 说出非结构化剪枝与结构化剪枝的区别与优缺点

## 资料

- [llm-action](https://github.com/liguodongiot/llm-action)：分布式训练并行技术（10 篇）、分布式框架、推理引擎与推理优化、LLM压缩（量化 / 稀疏化 / 蒸馏）、LLM性能分析、AI 基础设施
- [LLM-RL-Visualized](https://github.com/changyeyu/LLM-RL-Visualized) 第 10 部分 `#header-102`–`121`：性能优化技术图谱、数值表示与量化、前向反向传播、梯度累积、Gradient Checkpoint、MHA/GQA/MQA/MLA、剪枝、蒸馏
- [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)、[How to Scale Your Model](https://jax-ml.github.io/scaling-book/)
- 论文清单见 [资料索引](../00-导航/资料索引.md)「工程与效率」一组
