"""策略梯度算法。每个示例可以单独运行。"""


# 示例 1
from math import exp

def prob(z):
    return 1 / (1 + exp(-z))

z = 0.0
for step in range(20):
    p = prob(z)
    gradient = (0.755 - 0.6) * p * (1 - p)
    z += gradient   # 学习率取 1，做梯度上升
print(round(prob(z), 3))
assert 0.67 < prob(z) < 0.69
