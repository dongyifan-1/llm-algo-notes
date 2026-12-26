def then(early, late):
    a, b = early
    c, d = late
    return c * a, c * b + d

def apply(pair, h):
    a, b = pair
    return a * h + b

x, y, z = (0, 8), (0.5, 1), (0.25, 0)
h = 10
for step in (x, y, z):
    h = apply(step, h)
    print("当前状态", h)
left = then(then(x, y), z)
right = then(x, then(y, z))
reverse = then(then(z, y), x)
print("两种分组与逆序", apply(left, 10), apply(right, 10), apply(reverse, 10))
print("频率相对倍数", [(1 - g) / 4 + g for g in (0, 0.5, 1)])
assert left == right and apply(left, 10) == h
assert apply(reverse, 10) != h
