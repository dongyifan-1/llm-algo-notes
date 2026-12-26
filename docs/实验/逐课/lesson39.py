def mib(layers, width, tokens=2048, size=2):
    return layers * width * tokens * size / 2**20

rows = [
    ("LLaMA 7B", 32, 2 * 32 * 128),
    ("Qwen2.5-7B", 28, 2 * 4 * 128),
    ("DeepSeek-V2 压缩表示", 60, 512 + 64),
]
for name, layers, width in rows:
    print(name, mib(layers, width), "MiB")

def dot(x, y):
    return sum(a * b for a, b in zip(x, y))

U = [[1, 2], [3, -1], [2, 0]]
q, c = [2, -1, 1], [3, 4]
key = [dot(row, c) for row in U]
query = [dot(col, q) for col in zip(*U)]
print("原打分与变换后打分", dot(q, key), dot(query, c))
assert dot(q, key) == dot(query, c)
assert [mib(l, w) for _, l, w in rows] == [1024, 112, 135]
