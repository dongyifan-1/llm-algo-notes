---
title: MOC · 大模型基础
tags:
  - MOC
  - 大模型基础
created: 2026-12-25
---

# 大模型基础（阶段 1 · 7 课）

[全书目录](../00-导航/学习路线.md)　[分词与嵌入](../教材/ch02.md) · [预测下一个词元](../教材/ch03.md) · [注意力](../教材/ch04.md) · [多头变体](../教材/ch05.md) · [位置与残差](../教材/ch06.md) · [完整架构](../教材/ch07.md) · [生成与解码](../教材/ch19.md)

本页沿用原讲义的模块内编号。全书按章阅读，练习按[主课总课号](../00-导航/课程与实验.md)查找。

> **模块目标**：能默写 Decoder-Only Transformer 的前向计算，解释每个组件的设计动机，算清参数与 KV Cache 显存。
> **学完能做到**：手写带 RoPE + GQA 的因果自注意力；估算 7B 模型参数量与 4K 上下文的 KV Cache；解释主流开源模型的架构差异。
> 对应资料：LLM-RL-Visualized 第 2 部分 `#header-3`–`8`、第 10 部分 `#header-102`–`121`；llm-action「LLM算法架构」。

[入门实验](../00-导航/从这里开始.md) · [逐课原图与练习](../00-导航/按问题找资料.md) · [单层解码器代码](../实验/decoder.py)

## 课程地图

| 课 | 主题 | 状态 | 核心问题 | 要点预告 |
|---|---|---|---|---|
| 01 | [Transformer 与注意力机制](01-Transformer与注意力机制.md) | ✅ | 自注意力在算什么？MHA/MQA/GQA/MLA 差在哪？ | $QK^\top/\sqrt{d_k}$、因果掩码、KV Cache 公式、参数量估算 |
| 02 | [生成与解码策略](02-生成与解码策略.md) | ✅ | 怎么从概率分布里挑 token？ | 贪婪、束搜索、温度、Top-K/Top-P、对比搜索、投机解码、DoLa |
| 03 | [位置编码：RoPE 与 ALiBi](03-位置编码-RoPE与ALiBi.md) | ✅ | 没有位置编码会怎样？RoPE 为什么能表达相对位置？ | 正弦编码、可学习编码、RoPE 的旋转矩阵与相对性、ALiBi 偏置、RoPE 外推（NTK/YaRN） |
| 04 | [归一化、激活与残差](04-归一化激活与残差.md) | ⬜ | 深层网络为什么训得动？ | LayerNorm vs RMSNorm、Pre-Norm vs Post-Norm、SwiGLU vs GELU、残差与梯度流 |
| 05 | [MoE 与稀疏专家](05-MoE与稀疏专家.md) | ⬜ | 总参数量 ≠ 激活参数量；路由怎么做？ | Top-K 路由、负载均衡损失、共享专家、DeepSeekMoE、Mixtral、训练与推理难点 |
| 06 | [多模态模型：VLM / MLLM / VLA](06-多模态模型.md) | ⬜ | 视觉如何接入语言模型？ | 视觉编码器（ViT/CLIP）、投影层、图文对齐、LLaVA 范式、VLA（视觉-语言-动作） |
| 07 | [长上下文与下一代架构](07-长上下文与下一代架构.md) | ⬜ | 上下文变长后哪里是瓶颈？ | 注意力复杂度、RoPE 外推、线性注意力、Mamba/SSM、Ring Attention、长上下文评测 |

## 本模块公式速记

- 注意力：$\text{softmax}\big(QK^\top/\sqrt{d_k} + M\big)V$
- KV Cache：$2 \times L \times n_{kv} \times d_{head} \times T \times \text{bytes}$
- 单层参数：MHA $4d^2$ + SwiGLU $3dd_{ff}$；GQA 注意力 $2d^2 + 2d^2 g/h$
- RoPE：对每对维度做二维旋转，角度 $m\theta_i$，$\theta_i = 10000^{-2i/d}$；内积 $q^\top R_{n-m} k$ 只依赖相对位置
- ALiBi：$\text{score}_{ij} = q_i\cdot k_j/\sqrt{d_k} - m_h(i-j)$，斜率 $m_h = 2^{-8h/H}$
- RMSNorm：$x/\sqrt{\text{mean}(x^2)+\epsilon}\odot\gamma$
- SwiGLU：$(\text{Swish}(xW_{gate})\odot xW_{up})W_{down}$

## 学完自检

- [ ] 白板画出 Decoder-Only Block 并标出每个张量形状
- [ ] 现场算出 LLaMA-2 7B 在 4K 上下文下的 KV Cache（2 GiB）
- [ ] 说出 MHA / MQA / GQA / MLA 各自的 K/V 头数与适用场景
- [ ] 解释 $\sqrt{d_k}$、因果掩码、残差、Pre-Norm 的作用
- [ ] 手推 RoPE 的相对性 $R_m^\top R_n = R_{n-m}$，并写出 ALiBi 偏置与斜率公式
- [ ] 说清投机解码的接受-拒绝流程，并证明输出分布不变

## 资料

- [LLM-RL-Visualized](https://github.com/changyeyu/LLM-RL-Visualized) 第 2 部分（LLM 结构、生成与解码、输入输出层、多模态）、第 10 部分（MHA/GQA/MQA/MLA、RoPE、ALiBi、RMSNorm、SwiGLU、Pre/Post-norm、温度系数）
- [llm-action](https://github.com/liguodongiot/llm-action)「LLM算法架构」（LLaMA3、DeepSeek、Qwen、ChatGLM、Bloom、MoE 参数对比）
- 论文清单见 [资料索引](../00-导航/资料索引.md)「模型结构」与「解码策略」两组
