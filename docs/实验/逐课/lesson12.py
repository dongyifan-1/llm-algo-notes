from math import isclose

def dot(a, b):
    return sum(u*v for u, v in zip(a, b))

W = [[1., 0.], [0., 1.]]
x, target = [1., 2.], [2., 1.]
a, b = [1., 0.], [0., 0.]
for step in range(3):
    h = dot(a, x)
    y = [dot(row, x)+v*h for row, v in zip(W, b)]
    g = [u-v for u, v in zip(y, target)]
    da = [dot(b, g)*u for u in x]
    db = [v*h for v in g]
    if step == 0:
        assert da == [0., 0.] and db == [-1., 1.]
    print(step, "损失", round(dot(g, g)/2, 6))
    a = [u-0.1*v for u, v in zip(a, da)]
    b = [u-0.1*v for u, v in zip(b, db)]

for row, v in zip(W, b):
    merged = [w+v*u for w, u in zip(row, a)]
    for t in (x, [3., -2.]):
        assert isclose(dot(merged, t), dot(row, t)+v*dot(a, t))
print("两个输入的合并检查通过")
