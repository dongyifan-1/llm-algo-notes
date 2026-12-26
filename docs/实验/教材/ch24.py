"""模型评测。每个示例可以单独运行。"""


# 示例 1
totals = [90, 10]
for name, correct in [("甲", [90, 0]), ("乙", [72, 8])]:
    by_item = sum(correct) / sum(totals)
    rates = [c / n for c, n in zip(correct, totals)]
    by_group = sum(rates) / len(rates)
    print(name, by_item, by_group)
