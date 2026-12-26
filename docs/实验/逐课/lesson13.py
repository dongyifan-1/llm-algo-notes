from collections import Counter
from math import exp

docs = ["饮品 水", "饮品 水", "饮品 茶", "食物 米"]
for rows in (docs, list(dict.fromkeys(docs))):
    print(dict(Counter(s.split()[0] for s in rows)))

def train(target):
    z = [0., 0., 0.]
    for step in range(150):
        exps = [exp(x-max(z)) for x in z]
        q = [x/sum(exps) for x in exps]
        z = [x-0.5*(a-b) for x, a, b in zip(z, q, target)]
    return q

hard = train([1., 0., 0.])
soft = train([0.6, 0.3, 0.1])
for q in (hard, soft):
    print([round(v, 4) for v in q])
assert hard[1] == hard[2] and abs(soft[1]/soft[2]-3) < 0.001
