---
title: P08 · 指数、对数与 Softmax，把分数变成概率
tags: [基础准备, Softmax]
created: 2026-12-26
---

# P08 · 指数、对数与 Softmax，把分数变成概率

[基础篇](../教材/ch00.md) · [全书目录](../00-导航/学习路线.md) · [第 1 章 模型怎样学](../教材/ch01.md) · [第 3 章 预测下一个词元](../教材/ch03.md)

[14 课地图](学习地图.md) · [P08 源码](../实验/基础准备/p08.py) · [练习记录](../复盘/基础准备记录.md) · 约 45 分钟

**本课目标**　算出茶、水的概率，并让非常大的分数也能稳定计算。

**模型给茶打 2 分，给水打 1 分。茶的概率是三分之二吗？** 分数可能有负数，也可能加起来等于零。直接除以分数之和，有时会算出负概率。我们需要一种能把任意有限分数变成正数的办法。

先从 $2^3=8$ 读起。指数告诉你怎样从底数 2 和指数 3 得到 8。对数反过来问，要让 2 的几次方等于 8？答案是 $\log_2 8=3$。机器学习常用的底数是 $e$，约为 2.718。`exp(x)` 表示 $e^x$，`log(x)` 默认求自然对数 $\ln x$。

两个容易用到的关系是 $e^0=1$ 和 $e^{a+b}=e^a e^b$。因此 $\ln(uv)=\ln u+\ln v$，这里要求 $u,v$ 都为正。下一课会利用它把整段概率的乘积变成和。

## 在纸上算一遍

把候选分数记作 $z_i$。先取指数，每一项都大于零。再除以这些正数的和，总概率就恰好等于 1。

$$
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}},\qquad
p_{\text{茶}}=\frac{e^2}{e^2+e^1}=\frac{e}{e+1}.
$$

这就是 Softmax。茶的概率约为 0.731。把每个分数都减去同一个数 $m$，相当于把分子和分母同乘 $e^{-m}$，所以

$$
\frac{e^{z_i-m}}{\sum_j e^{z_j-m}}
=\frac{e^{-m}e^{z_i}}{e^{-m}\sum_j e^{z_j}}=p_i.
$$

取 $m$ 为最大分数，所有指数的输入都不大于零，至少有一项的指数等于 1。这能避免对 1002 直接求指数时出现数值溢出。

温度 $T>0$ 会先把分数变为 $z_i/T$。两项概率的比值为 $e^{(z_i-z_j)/T}$。降低温度会拉大高分与低分候选之间的概率比，不会自动纠正错误排名。

## 看图理解

```mermaid
flowchart TB
A["茶 1002，水 1001"] --> B["同时减去 1002"]
B --> C["茶 0，水负 1"]
C --> D["取指数，得到 1 和约 0.368"]
D --> E["各自除以总和"]
E --> F["茶约 0.731，水约 0.269"]
```

先减最大值，只保留分差。最后一步把同一组正权重除以相同的总数。

## 自测 1 · 先猜结果

只有茶和水两个候选，分数分别是 8 和 8。茶的概率是多少？

<div class="prep-practice" data-answer="0.5" data-hint="相同分数会得到相同的正权重。"></div>

<details markdown="block"><summary>查看思路和答案</summary>

两个候选各分一半。把两个 8 一起改成负 20 也一样。

</details>

## 动手写 Python

`max` 返回列表里的最大值。`for` 循环先生成正权重，再生成概率。温度必须大于零。注意输出列表中的第一个数始终代表茶。

用 IDLE 新建文件，复制完整代码，保存后在 Run 菜单选择 Run Module。忘了步骤可以回看 [P01](P01-第一行Python.md)。

```python
from math import exp, log

def softmax(scores, temperature):
    assert temperature > 0
    peak = max(scores)
    weights = []
    for score in scores:
        weights.append(exp((score - peak) / temperature))
    total = sum(weights)
    probs = []
    for weight in weights:
        probs.append(weight / total)
    return probs

temperature = 1.0
for pair in [[2, 1], [1002, 1001], [1, 1]]:
    p = softmax(pair, temperature)
    print(pair, "茶、水", round(p[0], 4), round(p[1], 4))
    assert abs(sum(p) - 1) < 1e-9
print("对数还原指数", round(log(exp(2)), 4))
```

**运行结果**

```text
[2, 1] 茶、水 0.7311 0.2689
[1002, 1001] 茶、水 0.7311 0.2689
[1, 1] 茶、水 0.5 0.5
对数还原指数 2.0
```

第一、二行只有绝对数值不同，分差同为 1，所以结果一样。第三行没有分差。程序先归一化再显示小数，别把四舍五入后的概率拿回去做后续损失计算。

P06 的得分矩阵也能这样处理。对每一行分别调用函数，让同一位顾客对所有店的权重加起来为 1。

## 只改一处

把温度从 1 改为 0.5。先判断哪一行不会变，再运行确认。

<details markdown="block"><summary>对照改法和运行结果</summary>

把 `temperature = 1.0` 改成 `temperature = 0.5`。其余行保持原样。

```text
[2, 1] 茶、水 0.8808 0.1192
[1002, 1001] 茶、水 0.8808 0.1192
[1, 1] 茶、水 0.5 0.5
对数还原指数 2.0
```

前两行的有效分差从 1 变成 2，茶的概率升高。第三行仍然平分。如果正确答案是水，降低温度反而更不利。

</details>

## 自测 2 至 4 · 合上讲义再回答

<details markdown="block"><summary>2. 为什么不能把负分直接当成负概率？</summary>

概率必须在 0 和 1 之间。原始分数只表达相对偏好，经过指数和归一化后才是概率。

</details>

<details markdown="block"><summary>3. 减去最大分数和除以温度有什么重要区别？</summary>

共同减去一个数不改变分差。除以温度通常会改变分差大小和概率分布。

</details>

<details markdown="block"><summary>4. 自然对数为 0 的正数是多少？</summary>

是 1，因为 e 的零次方等于 1。下一课会发现，给正确答案概率 1 时负对数损失为零。

</details>

## 继续学习

读 [Softmax 回归](https://zh.d2l.ai/chapter_linear-networks/softmax-regression.html)。再到[互动实验](../实验/预测下一个词元.html)改变温度，观察词元排名和概率。

[P07 · 条件概率、期望与方差，判断一个策略值不值得选](../00-基础准备/P07-概率期望与方差.md) · [P09 · 交叉熵和困惑度，预测对了为什么仍有损失](../00-基础准备/P09-交叉熵与困惑度.md)
