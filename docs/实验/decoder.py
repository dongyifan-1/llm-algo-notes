"""可逐行阅读的单头、单层 Decoder。固定随机权重，只演示前向传播。"""
from math import cos, sin, exp, sqrt, isclose
from random import Random
from next_token import softmax, VOCAB, TEXT

D, H = 4, 8                       # 每个词元 4 维，前馈层中间宽度 8
rng = Random(29)


def matrix(n, m):
    return [[rng.uniform(-0.5, 0.5) for _ in range(m)] for _ in range(n)]


def dot(x, y):
    assert len(x) == len(y)
    return sum(a * b for a, b in zip(x, y))


def project(x, w):
    return [dot(x, col) for col in zip(*w)]


def add(x, y):
    assert len(x) == len(y)
    return [a + b for a, b in zip(x, y)]


def rmsnorm(x, eps=1e-6):
    # 省略可学习的逐维增益，等同于每一维增益都是 1。
    scale = sqrt(dot(x, x) / len(x) + eps)
    return [v / scale for v in x]


def rope(x, pos):
    out = []
    for i in range(0, len(x), 2):
        angle = pos / (10000 ** (i / len(x)))
        a, b = x[i:i+2]
        out.extend([a*cos(angle) - b*sin(angle), a*sin(angle) + b*cos(angle)])
    return out


emb = matrix(len(VOCAB), D)
wq, wk, wv, wo = [matrix(D, D) for _ in range(4)]
gate, up, down = matrix(D, H), matrix(D, H), matrix(H, D)
head = matrix(D, len(VOCAB))


def swiglu(x):
    g, u = project(x, gate), project(x, up)
    mix = [a / (1 + exp(-a)) * b for a, b in zip(g, u)]
    return project(mix, down)


def forward(text, causal=True):
    x = [emb[VOCAB.index(c)] for c in text]
    norm = [rmsnorm(v) for v in x]
    q = [rope(project(v, wq), t) for t, v in enumerate(norm)]
    k = [rope(project(v, wk), t) for t, v in enumerate(norm)]
    values = [project(v, wv) for v in norm]
    weights, logits = [], []
    for t, query in enumerate(q):
        # 只取可见位置再做 softmax，和给未来位置加负无穷等价。
        stop = t + 1 if causal else len(x)
        scores = [dot(query, key) / sqrt(D) for key in k[:stop]]
        probs = softmax(scores) + [0.0] * (len(x) - stop)
        weights.append(probs)
        context = [dot(probs, col) for col in zip(*values)]
        u = add(x[t], project(context, wo))       # 第一次残差
        y = add(u, swiglu(rmsnorm(u)))           # 第二次残差
        logits.append(project(rmsnorm(y), head))
    return weights, logits


def main():
    print("随机权重，没有训练。只检验计算过程。")
    attn, logits = forward(TEXT)
    print("每行是一个查询位置，每列对应一个输入位置")
    print("     " + "     ".join(TEXT))
    for i, row in enumerate(attn):
        assert isclose(sum(row), 1.0) and not any(row[i+1:])
        print(TEXT[i], " ".join(f"{p:6.3f}" for p in row))
    print(f"注意力矩阵 {len(attn)} × {len(attn[0])}，词表分数 {len(logits)} × {len(logits[0])}")
    print("看到「我爱喝」时的词表概率")
    print("  ".join(f"{c} {p:.2%}" for c, p in zip(VOCAB, softmax(logits[2]))))
    for causal in [True, False]:
        a, b = [forward(s, causal)[1] for s in (TEXT, "我爱喝水")]
        delta = max(abs(u-v) for r, s in zip(a[:3], b[:3]) for u, v in zip(r, s))
        print("只改末字，前三行分数的最大绝对差", "有掩码" if causal else "无掩码", f"{delta:.6f}")
        assert (delta == 0.0) if causal else (delta > 1e-6)
    print("RMSNorm([3, 4])", [round(v, 4) for v in rmsnorm([3, 4])])
    print("前馈层权重数", sum(len(w)*len(w[0]) for w in [gate, up, down]))


if __name__ == "__main__":
    main()
