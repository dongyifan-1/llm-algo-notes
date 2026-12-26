"""复杂问题推理。每个示例可以单独运行。"""


# 示例 1
from collections import Counter

def valid(k):
    if type(k) is not int or k < 0:
        return False
    enough = 8 * (2 + k) >= 53
    minimal = k == 0 or 8 * (1 + k) < 53
    return enough and minimal

answers = [4, 4, 5, 6, 4]
print("票数最多", Counter(answers).most_common(1)[0][0])
print("通过检查", [k for k in answers if valid(k)])
