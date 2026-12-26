from random import Random

p, q = [0.2, 0.5, 0.3], [0.6, 0.3, 0.1]
keep = [min(x, y) for x, y in zip(p, q)]
gap = [x - y for x, y in zip(p, keep)]
alpha = sum(keep)
wrong = [k + (1 - alpha) * x for k, x in zip(keep, p)]
rng = Random(36)
counts = [0] * len(p)
for _ in range(30000):
    i = rng.choices(range(3), weights=q)[0]
    if rng.random() >= min(1, p[i] / q[i]):
        i = rng.choices(range(3), weights=gap)[0]
    counts[i] += 1
freq = [round(c / 30000, 3) for c in counts]
print("接受率", round(alpha, 3), "模拟频率", freq)
print("错误重抽的理论概率", [round(x, 3) for x in wrong])
print("三个草稿的期望产出", round(sum(alpha**j for j in range(4)), 3))
assert all(abs(a + b - x) < 1e-12 for a, b, x in zip(keep, gap, p))
assert max(abs(a - b) for a, b in zip(freq, p)) < 0.02
