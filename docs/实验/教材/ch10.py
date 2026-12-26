"""参数高效微调 PEFT。每个示例可以单独运行。"""


# 示例 1
def apply(matrix, x):
    return [sum(a*b for a, b in zip(row, x)) for row in matrix]

x, W = [2, 1], [[1, 0], [0, 1]]
A, B = [[1, -1]], [[0], [1]]
scale = 1
base = apply(W, x)
delta = apply(B, apply(A, x))
y = [v + scale*u for v, u in zip(base, delta)]
merged = [[W[i][j] + scale*B[i][0]*A[0][j] for j in range(2)]
          for i in range(2)]
print(y, merged)
assert apply(merged, x) == y
