"""RLHF 与奖励模型。每个示例可以单独运行。"""


# 示例 1
from math import exp, log, isclose

votes = [1, 1, 0, 1]  # 1 代表乙，0 代表甲
d = 0.0
for step in range(100):
    p = 1 / (1 + exp(-d))
    gradient = p - sum(votes) / len(votes)
    d -= 0.8 * gradient
print(round(d, 4), round(1 / (1 + exp(-d)), 2))
assert isclose(d, log(3), abs_tol=1e-6)
