"""DPO 算法。每个示例可以单独运行。"""


# 示例 1
from math import log, log1p, exp

def dpo(win, lose, beta=1):
    # 每对数字依次为当前概率、参考概率
    d = log(win[0] / win[1]) - log(lose[0] / lose[1])
    return round(log1p(exp(-beta * d)), 4)

full, brief = (0.4, 0.2), (0.6, 0.8)
print(dpo(full, brief), dpo(brief, full))
