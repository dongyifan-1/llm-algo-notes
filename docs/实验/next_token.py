"""一个前缀对应一行可训练的分数。只用 Python 标准库。"""
from math import exp, log, isclose
from argparse import ArgumentParser

VOCAB = "我爱喝水茶"
TEXT = "我爱喝茶"
# 为方便心算，先定下 exp(logit) 的值。每行都加起来等于 10。
WEIGHTS = [[1, 6, 1, 1, 1], [1, 1, 4, 2, 2], [1, 1, 1, 5, 2]]


def softmax(z, temperature=1.0):
    if temperature <= 0:
        raise ValueError("温度必须大于 0")
    peak = max(z)
    e = [exp((x - peak) / temperature) for x in z]
    return [x / sum(e) for x in e]


def loss(z, target):
    return -log(softmax(z)[target])


def train_one(z, target, rate=1.0):
    """对单个位置做梯度下降。此处直接将每个 logit 当作一个参数。"""
    p = softmax(z)
    gradient = [value - int(i == target) for i, value in enumerate(p)]
    return [x - rate * g for x, g in zip(z, gradient)]


def describe(p):
    return "  ".join(f"{word} {value:.2%}" for word, value in zip(VOCAB, p))


def main(steps, temperature):
    rows = [[log(n) for n in row] for row in WEIGHTS]
    targets = [VOCAB.index(c) for c in TEXT[1:]]
    print(f"样本  {TEXT}    词表顺序  {' '.join(VOCAB)}")
    losses = []
    for i, (z, y) in enumerate(zip(rows, targets), 1):
        losses.append(loss(z, y))
        print(f"已读 {TEXT[:i]:<3}  目标 {VOCAB[y]}  概率 {softmax(z)[y]:.1%}  损失 {losses[-1]:.4f}")
    print(f"全句三个位置的平均损失  {sum(losses)/len(losses):.4f}")
    print(f"只监督最后一个字的损失  {losses[-1]:.4f}")
    z, y = rows[-1], targets[-1]
    print("\n只更新前缀「我爱喝」的分数，学习率为 1")
    for step in range(steps + 1):
        print(f"第 {step:2d} 步  {describe(softmax(z))}  损失 {loss(z, y):.4f}")
        if step < steps:
            z = train_one(z, y)
    print(f"\n推理温度 {temperature:g}  {describe(softmax(z, temperature))}")
    print(f"训练损失仍按温度 1 计算  {loss(z, y):.4f}")
    assert isclose(sum(softmax(z, temperature)), 1)
    assert steps == 0 or loss(z, y) < losses[-1]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, choices=range(21), default=1, metavar="0..20")
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()
    if not 0.1 <= args.temperature <= 5:
        parser.error("请将温度设在 0.1 到 5 之间")
    main(args.steps, args.temperature)
