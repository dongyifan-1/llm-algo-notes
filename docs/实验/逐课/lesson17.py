from random import Random
from math import exp
from statistics import mean, pvariance

rng = Random(17)
def sample(p, baseline):
    a = int(rng.random() < p)
    score = (2., 2.6)[a]
    return (score-baseline)*(a-p)

for baseline in (0., 2.3):
    g = [sample(0.5, baseline) for _ in range(20000)]
    print("均值、方差", round(mean(g), 4), round(pvariance(g), 4))
    assert abs(mean(g)-0.15) < 0.03

z = 0.
for step in range(80):
    p = 1/(1+exp(-z))
    grad = mean(sample(p, 2.3) for _ in range(32))
    z += 0.5*grad
print("训练后检查概率", round(1/(1+exp(-z)), 4))
assert z > 2
