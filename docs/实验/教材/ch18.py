"""可验证奖励与推理模型训练。每个示例可以单独运行。"""


# 示例 1
import re

def pay(subtotal):
    return subtotal - 4 if subtotal >= 30 else subtotal

assert [pay(x) for x in (29, 30, 31)] == [29, 26, 27]
expected = pay(3 * 8 + 2 * 5)
for text in ["30", "30元", "34", "130"]:
    format_ok = re.fullmatch(r"(0|[1-9][0-9]*)", text) is not None
    reward = int(format_ok and text == str(expected))
    print(text, int(str(expected) in text), reward)
