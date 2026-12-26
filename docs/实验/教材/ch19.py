"""文本生成与解码算法。每个示例可以单独运行。"""


# 示例 1
def nucleus(t, threshold):
    weights = [p ** (1 / t) for p in (0.6, 0.3, 0.1)]  # 已按概率降序
    keep = []
    for word, w in zip("水茶汤", weights):
        keep.append((word, w))
        if sum(v for _, v in keep) >= threshold * sum(weights):
            break
    total = sum(v for _, v in keep)
    return {word: round(v / total, 3) for word, v in keep}

for t in (1, 0.5):
    print(nucleus(t, 0.75))
