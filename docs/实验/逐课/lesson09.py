from math import exp, log, isclose

samples = ["我喝茶", "他喝茶", "她喝茶", "我喝水"]
targets = [int(s[-1] == "茶") for s in samples]
freq = sum(targets) / len(targets)
z = 0.0
for step in range(101):
    p = 1 / (1 + exp(-z))
    loss = -sum(log(p if y else 1-p) for y in targets) / len(targets)
    if step in (0, 4, 100):
        print(step, "茶的概率", round(p, 4), "困惑度", round(exp(loss), 4))
    z -= 0.5 * (p - freq)
assert isclose(p, freq, abs_tol=1e-4)
