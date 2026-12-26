"""数学与编程基础。每个示例可以单独运行。"""


# 示例 1
def training_pairs(text):
    tokens = list(text)
    return [(tokens[:i], tokens[i]) for i in range(1, len(tokens))]

pairs = training_pairs("我爱喝茶")
assert len(pairs) == 3
print(pairs[-1])  # (['我', '爱', '喝'], '茶')


# 示例 2
from math import exp, log

z = [log(p) for p in (0.4, 0.3, 0.2, 0.1)]
p = [exp(v) / sum(exp(t) for t in z) for v in z]
gradient = [v - int(i == 0) for i, v in enumerate(p)]
print(round(-log(p[0]), 4), [round(g, 3) for g in gradient])
