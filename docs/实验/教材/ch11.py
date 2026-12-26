"""强化学习基本概念。每个示例可以单独运行。"""


# 示例 1
from math import isclose

direct, checked, gamma = 0.60, 0.95, 0.90
threshold = gamma * checked - direct
for cost in [0.10, 0.30]:
    value = -cost + gamma * checked
    print(cost, round(value, 3), "检查" if value > direct else "直接交卷")
assert isclose(threshold, 0.255)
