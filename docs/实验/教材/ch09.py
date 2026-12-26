"""监督微调 SFT。每个示例可以单独运行。"""


# 示例 1
from math import log

tokens = ["用户", "问题", "助手", "水", "结束"]
# 第 i 项表示位置 i 的输出给下一个真实词元的概率
probs = [0.1, 0.2, 0.5, 0.8]
mask = [0, 0, 0, 1, 1]
losses = []
for j in range(1, len(tokens)):
    if mask[j]:
        print(tokens[j-1], "预测", tokens[j])
        losses.append(-log(probs[j-1]))
assert losses, "没有留下回答"
print(round(sum(losses) / len(losses), 3))
