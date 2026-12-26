"""GRPO 算法。每个示例可以单独运行。"""


# 示例 1
from statistics import mean, pstdev

def advantage(scores):
    mu, sd = mean(scores), pstdev(scores)
    if sd == 0:
        return [0.0] * len(scores)
    return [round((r - mu) / sd, 3) for r in scores]

for hits in (1, 2, 4):
    print(advantage([1] * hits + [0] * (4 - hits)))


# 示例 2
from math import log

def compare(p):
    odds_ratio = (p / (1 - p)) / (0.2 / 0.8)
    dpo_loss = log(1 + 1 / odds_ratio)
    good = min(p / 0.4, 1.2)
    bad = -max((1 - p) / 0.6, 0.8)
    return round(dpo_loss, 4), round((good + bad) / 2, 4)

print(compare(0.4))
print(compare(0.5))
