"""神经网络如何预测下一个 Token。每个示例可以单独运行。"""


# 示例 1
from math import exp, log, isclose

def project(x, matrix):
    return [sum(a*b for a, b in zip(x, col)) for col in zip(*matrix)]

def softmax(z):
    a = [exp(v - max(z)) for v in z]
    return [v / sum(a) for v in a]

u = project([2, 1], [[1, -1], [-1, 1]])
h = [max(0, v) for v in u]
z = project(h, [[log(3), log(2), 0], [0, 1, 1]])
p = softmax(z)
print(h, [round(v, 4) for v in p])
print("贪婪选择", "茶水奶"[p.index(max(p))])
q = softmax([v + 1000 for v in z])
assert all(isclose(a, b) for a, b in zip(p, q))
