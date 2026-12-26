"""训练优化。每个示例可以单独运行。"""


# 示例 1
batches = [[2, 4], [1] * 6]
means = [sum(row) / len(row) for row in batches]
naive = sum(means) / len(means)
weighted = sum(m * len(r) for m, r in zip(means, batches))
weighted /= sum(map(len, batches))
print(naive, weighted, 1 - 0.1 * weighted)
