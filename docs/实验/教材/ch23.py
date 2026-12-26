"""推理与部署优化。每个示例可以单独运行。"""


# 示例 1
from math import ceil

lengths = [17, 31, 65]
slot_kib = 128
reserved = len(lengths) * 128  # 每条最多留 128 个位置
print("预留 MiB", reserved * slot_kib / 1024)
for block in (16, 32):
    slots = sum(ceil(t / block) * block for t in lengths)
    print(block, slots - sum(lengths), slots * slot_kib / 1024)
