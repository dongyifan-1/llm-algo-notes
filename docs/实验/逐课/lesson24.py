from statistics import mean, pstdev
from math import isclose

def compare(r, greedy):
    assert len(r) > 1
    mu, s = mean(r), pstdev(r)
    group = [(v-mu)/s if s else 0 for v in r]
    loo = [v-(sum(r)-v)/(len(r)-1) for v in r]
    remax = [v-greedy for v in r]
    assert isclose(sum(group), 0, abs_tol=1e-9)
    assert isclose(sum(loo), 0, abs_tol=1e-9)
    for name, a in zip(("GRPO","RLOO","ReMax"), (group, loo, remax)):
        print(name, [round(x, 3) for x in a])
    return group

a = compare([0,0,1,1], 1)
b = compare([2,2,4,4], 4)
c = compare([1,1,1,1], 0)
assert a == b and c == [0]*4
