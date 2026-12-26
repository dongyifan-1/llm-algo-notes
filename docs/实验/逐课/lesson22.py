from math import log, isclose

old = [0.6, 0.5]
ref = [0.3, 0.5]
new = [0.78, 0.45]
values = [0.4, 0.8]
rewards = [-0.1*log(a/b) for a, b in zip(old, ref)]
rewards[-1] += 1.0
returns = [sum(rewards[t:]) for t in range(len(old))]
terms = []
for t, (ret, value) in enumerate(zip(returns, values)):
    adv = ret-value
    ratio = new[t]/old[t]
    term = min(ratio*adv, max(0.8, min(1.2, ratio))*adv)
    terms.append(term)
    print(t, "奖励、优势、比率、目标", [round(v, 4) for v in
                                      (rewards[t], adv, ratio, term)])
assert isclose(returns[0], 1-0.1*log(2))
assert isclose(terms[0], 1.2*(returns[0]-0.4))
print("平均策略目标", round(sum(terms)/len(terms), 4))
