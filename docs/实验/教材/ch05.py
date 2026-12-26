"""注意力机制的演进。每个示例可以单独运行。"""


# 示例 1
layers, tokens, width, nbytes = 16, 2048, 64, 2
def mib(numbers_per_token):
    return layers * tokens * numbers_per_token * nbytes / 2**20

for name, kv_heads in [("MHA", 4), ("GQA", 2), ("MQA", 1)]:
    print(name, mib(2 * kv_heads * width))
print("MLA", mib(96 + 16))
