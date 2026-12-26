"""Transformer 核心组件。每个示例可以单独运行。"""


# 示例 1
from math import pi, cos, sin, isclose

def rotate(pos):
    a = pos * pi / 3
    return cos(a), sin(a)

def score(i, j):
    return sum(x*y for x, y in zip(rotate(i), rotate(j)))

print([round(score(*p), 3) for p in [(2, 1), (5, 4), (5, 3)]])
assert isclose(score(2, 1), score(5, 4))
print([-0.2 * (5-j) for j in [4, 0]])
