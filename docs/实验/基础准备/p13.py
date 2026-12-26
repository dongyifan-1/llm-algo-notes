from math import exp, log

x = 2.0
y = 1
u = 0.5
v = 1.0

def forward(u, v):
    h = max(0, u * x)
    p = 1 / (1 + exp(-v * h))
    return h, p

def loss(u, v):
    h, p = forward(u, v)
    return -y * log(p) - (1 - y) * log(1 - p)

h, p = forward(u, v)
g = p - y
dv = g * h
du = 0
if u * x > 0:
    du = g * v * x
eps = 0.00001
num_u = (loss(u + eps, v) - loss(u - eps, v)) / (2 * eps)
num_v = (loss(u, v + eps) - loss(u, v - eps)) / (2 * eps)
print("茶的概率", round(p, 5))
print("第一层，公式和数值", round(du, 5), round(num_u, 5))
print("第二层，公式和数值", round(dv, 5), round(num_v, 5))
assert abs(du - num_u) < 0.000001
assert abs(dv - num_v) < 0.000001
print("更新前后损失", round(loss(u, v), 5),
      round(loss(u - 0.1 * du, v - 0.1 * dv), 5))
