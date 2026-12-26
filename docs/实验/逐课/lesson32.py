from struct import pack, unpack
from math import isclose

def half(x):
    return unpack("e", pack("e", x))[0]

low = master = 1.0
for _ in range(1000):
    low = half(low+1e-4)
    master += 1e-4
print("逐次舍入", low, "高精度累计后转换", half(master))
g, scale = 1e-8, 2**15
raw = half(g)
scaled = half(g*scale)/scale
print("直接转换", raw, "先缩放", format(scaled, ".6g"))
assert low == 1 and isclose(master, 1.1)
assert raw == 0 and abs(scaled-g) < 1e-10
