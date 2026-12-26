P = 7_000_000_000
for d in (1, 4, 8):
    sizes = [P*b/1e9 for b in (16, 4+12/d, 2+14/d, 16/d)]
    print(d, "卡，每卡 GB", sizes)
assert sizes[-1] == 14 and sizes[1] == 38.5

def linear(x, w):
    return [sum(a*b for a,b in zip(x, col)) for col in zip(*w)]

x = [2, 3]
w = [[1,2,3,4], [4,3,2,1]]
by_cols = linear(x,[r[:2] for r in w]) + linear(x,[r[2:] for r in w])
partials = [linear([v],[row]) for v,row in zip(x,w)]
by_rows = [sum(values) for values in zip(*partials)]
assert by_cols == by_rows == linear(x,w)
print("矩阵输出", by_rows)
