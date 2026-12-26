"""Attention 注意力机制。每个示例可以单独运行。"""


# 示例 1
from math import exp, log, sqrt, isclose

def attend(q, keys, values, t):
    scores = [sum(a*b for a, b in zip(q, k)) / sqrt(len(q))
              for k in keys[:t+1]]
    w = [exp(s - max(scores)) for s in scores]
    return sum(a*b for a, b in zip(w, values)) / sum(w)

keys = [[0], [log(3)], [10]]
for future in [100, -999]:
    y = attend([1], keys, [2, 6, future], 1)
    print(round(y, 3))
    assert isclose(y, 5)
