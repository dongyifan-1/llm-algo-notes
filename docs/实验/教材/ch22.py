"""分布式训练。每个示例可以单独运行。"""


# 示例 1
def estimate(group, block_gb):
    saved = 16 / group
    missing = block_gb * (group - 1) / group
    return saved + missing

for width in (0.4, 2.0):
    print(width, round(estimate(4, width), 2))
