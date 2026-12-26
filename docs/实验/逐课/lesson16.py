from itertools import product
from statistics import mean
from math import isclose

pairs = list(product([0.8, 1.2], repeat=2))
bias = mean(max(row) for row in pairs) - 1
assert isclose(bias, 0.1)
print("最大值偏差", round(bias, 2))

online = [3.0, 2.0]
target = [1.0, 2.5]
chosen = max(range(2), key=online.__getitem__)
actual = 1
def backup(v, done=False):
    return 1 + 0.9*(1-int(done))*v

for method, v in [("SARSA", online[actual]), ("Q", max(online)),
                  ("DQN", max(target)), ("Double", target[chosen])]:
    y = backup(v)
    updated = 2 + 0.5*(y-2)
    print(method, "目标", y, "更新后", round(updated, 3))
    assert backup(v, True) == 1
