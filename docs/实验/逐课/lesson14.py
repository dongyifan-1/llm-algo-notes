from math import isclose

def discounted(rewards, gamma):
    value = 0.0
    for reward in reversed(rewards):
        value = reward + gamma*value
    return value

policy = [0.75, 0.25]
for gamma in (0.5, 0.75, 0.9, 1.0):
    q = [discounted(path, gamma) for path in ([2], [-1, 4])]
    v = sum(p*x for p, x in zip(policy, q))
    adv = [x-v for x in q]
    print(gamma, "价值", round(v, 3), "优势", [round(a, 3) for a in adv])
    assert isclose(sum(p*a for p, a in zip(policy, adv)), 0, abs_tol=1e-12)
