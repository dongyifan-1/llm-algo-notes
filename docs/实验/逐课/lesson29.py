from math import exp, log
from statistics import mean

paths = {"短": [0.9,0.9], "长": [0.95]*5, "薄弱一步": [0.99,0.65,0.99]}
def joint(scores):
    return exp(sum(log(p) for p in scores))

for name, scores in paths.items():
    print(name, [round(f(scores),4) for f in (mean,min,joint)])
assert joint(paths["短"]) > joint(paths["长"])
assert mean(paths["短"]) < mean(paths["长"])

def check(first, last):
    local = [first == 2+3, last == first*4]
    error = next((i for i, ok in enumerate(local, 1) if not ok), None)
    return last == 20, error

print("最终正确、首错位置", check(6,20))
assert check(6,20) == (True,1) and check(5,20) == (True,None)
