from collections import defaultdict
from math import log, sqrt
from random import Random

reward = {"AA": 0.6, "AB": 0.4, "BA": 0.2, "BB": 1.0}
visits, total = defaultdict(int), defaultdict(float)
rng = Random(28)
def uct(parent, child):
    n = visits[child]
    return total[child]/n + 0.8*sqrt(log(visits[parent])/n)

for trial in range(120):
    path = [""]
    while len(path[-1]) < 2:
        node = path[-1]
        kids = [node+c for c in "AB"]
        new = [c for c in kids if not visits[c]]
        if new:
            path.append(rng.choice(new))
            break
        path.append(max(kids, key=lambda c: uct(node, c)))
    leaf = path[-1]
    while len(leaf) < 2:
        leaf += rng.choice("AB")
    for node in path:
        visits[node] += 1
        total[node] += reward[leaf]

answer = max(reward, key=visits.get)
print("首步访问次数", visits["A"], visits["B"])
print("叶子访问次数", {s:visits[s] for s in reward})
print("建议", answer)
assert visits[""] == 120 and answer == "BB"
