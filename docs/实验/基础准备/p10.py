def loss(w):
    z = 2 * w + 1
    return (z - 5) ** 2

w = 1.0
z = 2 * w + 1
analytic = 2 * (z - 5) * 2
h = 0.0001
forward = (loss(w + h) - loss(w)) / h
central = (loss(w + h) - loss(w - h)) / (2 * h)
print("输出、损失", z, loss(w))
print("公式、单边、中心", analytic, round(forward, 6), round(central, 6))
assert abs(analytic - central) < 0.000001
