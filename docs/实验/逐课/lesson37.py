from math import sqrt

w = [0.1, 0.8]
X = [[100, 1], [-80, 1], [60, -1]]

def mse(values):
    return sum(v * v for v in values) / len(values)

def error(candidate):
    diff = [a - b for a, b in zip(candidate, w)]
    dy = [sum(a * b for a, b in zip(row, diff)) for row in X]
    return round(mse(diff), 6), round(mse(dy), 6)

score = [abs(v) * sqrt(sum(x[j]**2 for x in X)) for j, v in enumerate(w)]
s = max(map(abs, w)) / 7
quant = [round(v / s) * s for v in w]
small = [0, w[1]]
aware = [w[0], 0]
print("重要性", [round(v, 3) for v in score])
for label, v in [("删小权重", small), ("按激活剪", aware), ("四位量化", quant)]:
    print(label, "权重和输出的均方误差", error(v))
assert score[0] > score[1]
assert error(small)[0] < error(aware)[0] and error(small)[1] > error(aware)[1]
