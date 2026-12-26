---
title: 第 39 课 · 读懂 LLaMA、Qwen 与 DeepSeek 的架构差异
tags: [评测与架构, MHA, GQA, MLA, MoE]
status: ⬜
created: 2026-12-26
---

# 第 39 课 · 读懂 LLaMA、Qwen 与 DeepSeek 的架构差异

**配套教材**　[第 5 章 多头变体](../教材/ch05.md) · [第 25 章 模型架构](../教材/ch25.md) · [全书目录](../00-导航/学习路线.md)

[课程目录](../00-导航/课程与实验.md) · [第 39 课代码](../实验/逐课/lesson39.py) · [本阶段](MOC-评测与架构.md)

**只看到配置里的 128 个注意力头，就能判断这个模型的缓存最大吗？**

读模型时先写全版本名，再分两处看。注意力负责从前面的词元取信息，决定了要留下哪种历史表示。前馈层对每个位置的表示做变换，可以是所有词元共用的稠密网络，也可以让路由器为每个词元挑几个专家。两处的选择可以独立组合。

| 具体版本 | 层数与隐藏维度 | 注意力与历史表示 | 前馈层 |
|---|---|---|---|
| 初代 LLaMA 7B | 32 层，4096 | MHA，32 个查询头，各有自己的键和值 | 稠密 SwiGLU |
| Qwen2.5-7B 基座 | 28 层，3584 | GQA，28 个查询头共享 4 组键和值 | 稠密 SwiGLU |
| DeepSeek-V2 基座 | 60 层，5120 | MLA，128 个查询头，可缓存 512 维压缩向量和 64 维位置键 | 首层稠密，其余 MoE，每个词元选 160 个路由专家中的 6 个，另有 2 个共享专家 |

这三个例子都用 RMSNorm。初代 LLaMA 的结论不能直接套给其他代。查配置时把 `num_attention_heads` 和 `num_key_value_heads` 分开读。遇到 `kv_lora_rank` 和 `qk_rope_head_dim`，还得看实现究竟把什么放进缓存。

## 公式与推导

普通 MHA 和 GQA 中，设键和值的每头维数都为 $d$，每个词元每层存 $2h_{kv}d$ 个数。前两行的头维都是 128，分别可由 $4096/32$ 和 $3584/28$ 得到。第二行每组服务 $28/4=7$ 个查询头。

MLA 先把历史表示压成公共向量 $c_t$。先忽略位置部分。第 $i$ 个头的内容键和值分别写成 $U_i^Kc_t$、$U_i^Vc_t$。利用矩阵乘法结合律，

$$
q_i^\top(U_i^Kc_t)=((U_i^K)^\top q_i)^\top c_t.
$$

可以把键的变换移到当前查询一侧。值的变换也可以等历史向量按注意力权重 $a_{it}$ 汇总后再做，

$$
\sum_t a_{it}U_i^Vc_t=U_i^V\left(\sum_t a_{it}c_t\right).
$$

带旋转位置编码的部分依赖位置，不能照搬上面的固定变换。DeepSeek-V2 把这一部分分开，给内容分数再加 $({q_i^R})^\top k_t^R$，一起缩放后归一化。理想压缩缓存每层每位置只需 $512+64=576$ 个数。512 维已经共同表示 K 和 V，无需再乘 2。

## 图解

```mermaid
flowchart TB
A["历史位置的隐藏表示"] --> B["缓存公共内容，512 维"]
A --> C["缓存旋转后的位置键，64 维"]
D["当前查询的内容部分"] --> E["变换后与公共内容点积"]
B --> E
C --> F["与当前查询的位置部分点积"]
E --> G["加和、缩放，再对历史位置做 softmax"]
F --> G
B --> H["按权重汇总公共内容，再投影到值空间"]
G --> H
```

图里只有中间两块历史信息需要长期保存。多个头仍然能用不同的投影读取同一份压缩内容。

## 为什么还得单独看专家

路由只决定一个词元用哪些前馈网络。即使每个词元只用一小部分专家，系统仍要让其他专家的权重可用。不同词元也可能选不同专家。用激活参数量推算整套模型的存储会低估需求。反过来，用总参数量估算每个词元的前馈计算量也可能高估。

比较缓存时统一词元数、批量、精度和是否分片。比较最终成本时还要考虑同一段文字在不同分词器下的长度、权重、通信与实现。下面的算例只比较一条序列的理论缓存。

## 代码实战

按 2048 个位置、每元素 2 字节计算容量。再用一组二维数据验证把矩阵从历史键移到查询一侧，打分保持不变。

在包含 `实验` 文件夹的目录运行 `python3 -B 实验/逐课/lesson39.py`，也可以直接复制下方代码。仅使用 Python 标准库。

```python
def mib(layers, width, tokens=2048, size=2):
    return layers * width * tokens * size / 2**20

rows = [
    ("LLaMA 7B", 32, 2 * 32 * 128),
    ("Qwen2.5-7B", 28, 2 * 4 * 128),
    ("DeepSeek-V2 压缩表示", 60, 512 + 64),
]
for name, layers, width in rows:
    print(name, mib(layers, width), "MiB")

def dot(x, y):
    return sum(a * b for a, b in zip(x, y))

U = [[1, 2], [3, -1], [2, 0]]
q, c = [2, -1, 1], [3, 4]
key = [dot(row, c) for row in U]
query = [dot(col, q) for col in zip(*U)]
print("原打分与变换后打分", dot(q, key), dot(query, c))
assert dot(q, key) == dot(query, c)
assert [mib(l, w) for _, l, w in rows] == [1024, 112, 135]
```

**运行结果**

```text
LLaMA 7B 1024.0 MiB
Qwen2.5-7B 112.0 MiB
DeepSeek-V2 压缩表示 135.0 MiB
原打分与变换后打分 23 23
```

DeepSeek-V2 每层只需 576 个数，比 Qwen 这里的 1024 个少。但它有 60 层，所以整段缓存反而略大。试着求出在其他条件相同时，576 维的模型最多用多少层才不超过 112 MiB。再把矩阵换成另一组不对称的数，确认转置方向。

<div id="quiz" markdown="block"></div>

## 自测题

<details markdown="block"><summary>1. Qwen 这份配置每个查询头都需要一份独立 KV 吗？</summary>

不需要。28 个查询头共享 4 组 KV，每 7 个查询头共用一组。

</details>

<details markdown="block"><summary>2. 为什么不能拿 5120 除以 128 当作 DeepSeek-V2 的键头维度？</summary>

它显式配置了独立的投影维度。内容键为 128 维，位置部分 64 维。隐藏宽度不限定两者的和。

</details>

<details markdown="block"><summary>3. 只保留 512 维压缩内容够吗？</summary>

在本课的 MLA 设计里还要保留 64 维的位置键。漏掉它既少算空间，也丢失位置打分。

</details>

<details markdown="block"><summary>4. 每位置每层 576 个数时，多少层开始超过第二行模型的缓存？</summary>

28 乘 1024 再除以 576 是 49 又 7/9。49 层还没超过，50 层开始超过。

</details>

## 对照原文

- 查 [LLaMA 原论文表 2](https://arxiv.org/abs/2302.13971)、[Qwen2.5 报告](https://arxiv.org/abs/2412.15115)和 [Qwen2.5-7B 配置](https://huggingface.co/Qwen/Qwen2.5-7B/blob/main/config.json)。
- 对读 [DeepSeek-V2 第 2 节](https://arxiv.org/abs/2405.04434)与[对应配置](https://huggingface.co/deepseek-ai/DeepSeek-V2/blob/main/config.json)。通过 [llm-action 架构目录](https://github.com/liguodongiot/llm-action#llm算法架构)找其他版本做同样计算。

[第 38 课 · 基准评测、分类指标与模型裁判](../09-评测与架构/01-基准评测与模型裁判.md) · [第 40 课 · 长上下文进阶 · YaRN、Ring Attention 与 Mamba](../09-评测与架构/03-长上下文与选择性状态空间.md)
