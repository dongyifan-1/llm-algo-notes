from math import exp, log

def softmax(scores, temperature):
    assert temperature > 0
    peak = max(scores)
    weights = []
    for score in scores:
        weights.append(exp((score - peak) / temperature))
    total = sum(weights)
    probs = []
    for weight in weights:
        probs.append(weight / total)
    return probs

temperature = 1.0
for pair in [[2, 1], [1002, 1001], [1, 1]]:
    p = softmax(pair, temperature)
    print(pair, "茶、水", round(p[0], 4), round(p[1], 4))
    assert abs(sum(p) - 1) < 1e-9
print("对数还原指数", round(log(exp(2)), 4))
