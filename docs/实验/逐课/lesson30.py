from itertools import combinations
from math import comb, isclose

pool = [(6,0.81), (9,0.97), (6,0.91), (4,0.4), (8,0.6)]
n = len(pool)
c = sum(a == 6 for a, score in pool)
for k in range(1, n+1):
    subsets = list(combinations(pool, k))
    hits = sum(any(a == 6 for a, s in row) for row in subsets)
    correct = sum(max(row, key=lambda x:x[1])[0] == 6 for row in subsets)
    coverage = 1-comb(n-c,k)/comb(n,k)
    assert isclose(hits/len(subsets), coverage)
    assert correct <= hits
    print(k, "覆盖率", round(coverage,3), "选对率", round(correct/len(subsets),3))
