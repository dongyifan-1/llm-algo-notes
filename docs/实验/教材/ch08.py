"""预训练 Pre-training。每个示例可以单独运行。"""


# 示例 1
from collections import Counter
from math import log

def evaluate(labels):
    counts = Counter(labels)
    p = {k: v / len(labels) for k, v in counts.items()}
    def loss(data):
        return -sum(log(p[y]) for y in data) / len(data)
    return [round(x, 3) for x in (p["茶"], loss(labels), loss("茶水"))]

for rows in ["茶水", "茶"*10 + "水"]:
    print(evaluate(rows))
