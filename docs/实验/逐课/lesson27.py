from collections import Counter
from fractions import Fraction
from itertools import product
from math import isclose

def vote(answers):
    counts = Counter(Fraction(x) for x in answers)
    best = max(counts.values())
    winners = [x for x, n in counts.items() if n == best]
    return winners[0] if len(winners) == 1 else None

print("获选答案", vote(["6", "6.0", "12/2", "12", "12"]))
assert vote(["6","12"]) is None
for p in (0.3, 0.5, 0.7):
    mass = 0
    for bits in product((0, 1), repeat=3):
        k = sum(bits)
        if k >= 2:
            mass += p**k*(1-p)**(3-k)
    print(p, "三次投票", round(mass, 3))
    assert isclose(mass, 3*p*p-2*p**3)
