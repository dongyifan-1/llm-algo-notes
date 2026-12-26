from math import exp, log, isclose
from statistics import mean

def reward(fact, style):
    score = 0.4*fact + 0.6*style
    return round(score, 3), round(fact*score, 3)

print("保真、简短", reward(1, 0.2))
print("改错、流畅", reward(0, 1))
rows = [[1.]*2, [0.]*8]
seq = mean(mean(r) for r in rows)
tok = mean(x for r in rows for x in r)
print("按序列、按词元", seq, tok)
ratios = [2., 0.5]
geometric = exp(mean(log(r) for r in ratios))
token_clip = mean(min(r, 1.2) for r in ratios)
seq_clip = min(geometric, 1.2)
print("逐词元、逐序列裁剪", token_clip, seq_clip)
assert isclose(token_clip, 0.85) and isclose(seq_clip, 1)
assert reward(0, 1)[1] == 0 and tok < seq
