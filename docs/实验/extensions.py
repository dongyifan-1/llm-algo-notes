"""第 6 至 8 课的三个算例。直接运行或在交互环境中导入函数。"""
from collections import Counter
from math import isclose
from next_token import softmax


def route(scores, outputs, k=2):
    """按分数选 k 个专家，在选中集合中重新归一化。示例用标量代表专家输出。"""
    if not 1 <= k <= len(scores) == len(outputs):
        raise ValueError("分数与输出应一一对应，且 k 不能超过专家数")
    chosen = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:k]
    weights = softmax([scores[i] for i in chosen])
    value = sum(w * outputs[i] for w, i in zip(weights, chosen))
    return chosen, weights, value


def patch_count(height, width, patch):
    if min(height, width, patch) <= 0 or height % patch or width % patch:
        raise ValueError("这里假定图片边长是图块边长的整数倍")
    return (height // patch) * (width // patch)


def kv_bytes(tokens, layers=32, kv_heads=8, head_dim=128, element_bytes=2):
    """单序列、所有层同一配置，按实际词元个数计算，不含页内空闲与管理开销。"""
    return 2 * layers * tokens * kv_heads * head_dim * element_bytes


if __name__ == "__main__":
    print("第 6 课　四个专家中选两个，编号从 0 开始")
    idx, weights, value = route([2, 1, 0, -1], [10, 4, 7, 2])
    print("选中", idx, "权重", [round(w, 4) for w in weights], "输出", round(value, 4))
    assert isclose(value, 8.38635147178003)
    for choices in ([[0, 1]] * 4, [[0, 1], [2, 3], [0, 2], [1, 3]]):
        count = Counter(i for row in choices for i in row)
        print("按专家统计收到的词元数", [count[i] for i in range(4)])

    print("\n第 7 课　每个图块对应一个视觉词元，不加特殊标记")
    for side in [224, 448]:
        patches = patch_count(side, side, 16)
        print(f"{side} × {side} 像素，{patches} 个图块，另加 24 个文本词元，共 {patches+24} 个")
    assert patch_count(448, 448, 16) == 4 * patch_count(224, 224, 16)

    print("\n第 8 课　完整分数矩阵按单头计算，KV 缓存按全部 32 层计算")
    for n in [4096, 8192, 32768]:
        print(f"{n:5d} 个词元，矩阵有 {n*n:,} 项，8 个 KV 头 {kv_bytes(n)/2**30:.2f} GiB，"
              f"32 个 KV 头 {kv_bytes(n, kv_heads=32)/2**30:.2f} GiB")
    assert kv_bytes(4096) == 2**29
