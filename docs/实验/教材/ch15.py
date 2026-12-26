"""PPO 算法。每个示例可以单独运行。"""


# 示例 1
from math import log

def surrogate(new, old, advantage):
    ratio = new / old
    clipped = min(1.2, max(0.8, ratio))
    return min(ratio * advantage, clipped * advantage)

old, reference = 0.4, 0.2
for new in [0.6, 0.2]:
    print([round(surrogate(new, old, a), 2) for a in (2, -2)])
print(round(-0.1 * log(old / reference), 4))
