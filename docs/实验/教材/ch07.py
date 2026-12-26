"""完整的模型架构。每个示例可以单独运行。"""


# 示例 1
def cost(side, patch=16, text=8):
    assert side % patch == 0
    patches = (side // patch)**2
    n = text + patches
    return patches, n, n*(n+1)//2

print(cost(224))
print(cost(448))
