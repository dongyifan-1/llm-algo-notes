"""论文阅读与算法研究。每个示例可以单独运行。"""


# 示例 1
from collections import Counter
from fractions import Fraction

rows = [
    ("5", ["4", "5", "5.0"]),
    ("7", ["7", "6", "6"]),
    ("2", ["2", "2", "3"]),
    ("4", ["3", "4", "4"]),
    ("9", ["8", "9", "18/2"]),
    ("1", ["0", "0", "0"]),
]

def vote(items):
    counts = Counter(items)
    return max(items, key=counts.get)  # 平票时返回最早出现的最高票项

scores = []
for target, samples in rows:
    first = samples[0]
    raw = vote(samples)
    numeric = vote([Fraction(s) for s in samples])
    hits = [int(Fraction(a) == Fraction(target))
            for a in (first, raw, numeric)]
    scores.append(hits)

print("三种方法的答对数", [sum(col) for col in zip(*scores)])
wins = sum(c > a for a, b, c in scores)
losses = sum(c < a for a, b, c in scores)
print("改对、改错、净变化", wins, losses, (wins - losses) / len(rows))
