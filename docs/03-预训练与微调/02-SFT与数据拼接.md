---
title: 第 10 课 · SFT 的标签、掩码与数据拼接
tags: [预训练与微调, SFT, Packing]
status: ⬜
created: 2026-12-26
---

# 第 10 课 · SFT 的标签、掩码与数据拼接

**配套教材**　[第 9 章 监督微调](../教材/ch09.md) · [全书目录](../00-导航/学习路线.md)

[课程目录](../00-导航/课程与实验.md) · [第 10 课代码](../实验/逐课/lesson10.py) · [本阶段](MOC-预训练与微调.md)

**把两段对话放进同一行，模型会偷看上一位用户的答案吗？**

有两条独立样本。第一条问「喝什么」，回答「茶」。第二条问「吃什么」，回答「米饭」。我们希望模型看到问题，再学习怎样回答。把两条短样本拼成一行能减少填充，但在普通因果注意力下，靠后的位置可以读到前面整段内容。

先区分三个决定。提示词是否可读由注意力决定。哪个目标计分由标签决定。两个独立样本能否互相读取还取决于分段规则。

## 公式与推导

设拼接序列为 $x_0,\ldots,x_{T-1}$。$b_j$ 是位置 $j$ 的样本编号，$m_j$ 表示该词元是否属于监督范围。第 $j-1$ 行的输出负责预测第 $j$ 个词元。

$$
w_j=m_j\mathbf{1}[b_{j-1}=b_j],\quad
L=\frac{\sum_{j=1}^{T-1}w_j(-\ln p_{j-1}(x_j))}{\sum_{j=1}^{T-1}w_j}.
$$

指示函数去掉跨样本边界的预测。若首个回答词元前面有提示，就仍能从提示最后一行预测它。若分母为零，这一批没有监督信号，应先查截断和模板。

要实现独立样本的上下文，给注意力分数加上

$$
M_{ij}=\begin{cases}
0,&j\le i\ \text{且}\ b_i=b_j,\\
-\infty,&\text{其他情况}.
\end{cases}
$$

softmax 中 $e^{-\infty}=0$，所以屏蔽位置不会分到权重。重置位置编号只会改变位置特征。它无法代替这个分段条件。

## 图解

```mermaid
flowchart TB
A["问题和回答拼在一起"] --> B["按样本分段"]
B --> C["因果注意力只读同段前缀"]
C --> D["得到各行预测"]
A --> E["标记回答与结束符"]
E --> F["标签错开一位，忽略段首"]
D --> G["累计有效目标损失"]
F --> G
```

两种筛选发生在不同步骤。注意力掩码控制网络能读到什么，监督标签决定哪些预测参与平均。

## 把实现细节说清楚

全文训练、只监督回答、只监督最后一轮都是可能的设置。多轮对话应先按模板渲染，再核对角色边界和结束符。结束符是否计分影响模型学习何时停止。若填充符与结束符共用编号，按位置区分二者，避免把所有停止信号一起删掉。

[标签和损失实验](实验-标签和损失.md)给出了 `-100` 的完整例子。若训练器内部已做移位，传入同长度标签。手写损失时才按上面的下标自己配对。高效内核可以用各段长度表达边界，不必真的存下密集方阵。

## 代码实战

用单个符号表示整段问题。样本一有两个监督目标，样本二有三个。运行前，先写下第二个问题所在行可以看见哪几列。

在包含 `实验` 文件夹的目录运行 `python3 -B 实验/逐课/lesson10.py`，也可以直接复制下方代码。仅使用 Python 标准库。

```python
from math import log, isclose

segments = [["问饮", "茶", "停"], ["问食", "米", "饭", "停"]]
tokens = [t for seq in segments for t in seq]
part = [i for i, seq in enumerate(segments) for _ in seq]
pos = [j for seq in segments for j in range(len(seq))]
visible = [[int(b == c and j <= i) for j, c in enumerate(part)]
           for i, b in enumerate(part)]
for t, row in zip(tokens, visible):
    print(t, "".join(map(str, row)))

# 每个问题只占一个符号，段内其他位置全计分
pairs = [(i-1, i) for i in range(1, len(tokens)) if pos[i] > 0]
probs = [0.8, 0.9, 0.4, 0.5, 0.9]
assert len(pairs) == len(probs) and sum(visible[3]) == 1
assert all(part[i] == part[j] for i, j in pairs)
losses = [-log(p) for p in probs]
loss = sum(losses) / len(pairs)
print("配对", pairs)
print("平均损失", round(loss, 4))
assert isclose(loss, -log(0.8*0.9*0.4*0.5*0.9)/5)
```

**运行结果**

```text
问饮 1000000
茶 1100000
停 1110000
问食 0001000
米 0001100
饭 0001110
停 0001111
配对 [(0, 1), (1, 2), (3, 4), (4, 5), (5, 6)]
平均损失 0.4087
```

**对照实验**　去掉可见矩阵里的 `b == c and`，第四行就能读取前面三列，断言会提示问题。只改监督目标并不能消除这种信息泄漏。再试按两段分别求平均后等权合并，观察较短样本的权重怎样变化。

<div id="quiz" markdown="block"></div>

## 自测题

<details markdown="block"><summary>1. 为什么问题不计损失，模型仍能学会使用问题？</summary>

回答的预测依赖问题表示，回答损失仍可沿这条计算路径传回可训练参数。

</details>

<details markdown="block"><summary>2. 拼接两条样本需要预测第二段的第一个字吗？</summary>

独立样本不应由前一段末尾预测它。若用段内起始符，可以从这个起始符预测首字。

</details>

<details markdown="block"><summary>3. 两条样本分别有 1 和 3 个目标，平均损失为 2 和 0，按词元平均是多少？</summary>

总损失 2 除以 4，得到 0.5。等权平均两条样本则是 1。

</details>

<details markdown="block"><summary>4. 截断后只留下提示，训练时应该怎么办？</summary>

检查有效回答长度并丢弃或重新切分。把零分母强行改成 1 会掩盖数据问题。

</details>

## 对照原文

- [交叉熵图](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-14)与[样本拼接图](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-16)可以对照标签与可见范围。
- [TRL 的 SFT 说明](https://huggingface.co/docs/trl/en/sft_trainer)中查找 `completion_only_loss`、`assistant_only_loss` 与 `packing`，再读 [llm-action 示例](https://github.com/liguodongiot/llm-action/blob/main/llm-train/peft/clm/peft_lora_clm.ipynb)的标签构造。

[第 9 课 · 预训练目标与缩放定律](../03-预训练与微调/01-预训练目标与缩放定律.md) · [第 11 课 · 参数高效微调怎样选择训练位置](../03-预训练与微调/03-参数高效微调.md)
