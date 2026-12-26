import re

def verify(text, target):
    match = re.fullmatch(r"答案=([+-]?[0-9]{1,9})", text.strip())
    valid = int(match is not None)
    correct = int(bool(match) and int(match[1]) == target)
    return correct, valid

cases = ["答案=4", "答案=14", "答案=04", "答案=4 答案=5", "4", "答案=-4"]
for text in cases:
    c, f = verify(text, 4)
    print(text, "含4", int("4" in text), "得分", round(c+0.1*f, 1))
assert verify("答案=14", 4) == (0, 1)
assert verify("答案=04", 4) == (1, 1)
assert verify("答案=4 答案=5", 4) == (0, 0)
for q in (0.1, 0.5, 0.9):
    print(q, "四次采样有差异", round(1-q**4-(1-q)**4, 4))
