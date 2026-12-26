from collections import Counter

subjects = [(90, 90), (0, 10)]
micro = sum(c for c, n in subjects) / sum(n for c, n in subjects)
macro = sum(c / n for c, n in subjects) / len(subjects)
tp, fp, fn = 8, 4, 2
print("按题与按学科", micro, macro, "F1", round(2 * tp / (2 * tp + fp + fn), 3))
votes = [(0, 1), (0, 0), (1, 0), (None, 1)]
results = Counter()
for first, second in votes:
    if None in (first, second):
        results["涉及平局"] += 1
    elif "甲乙"[first] == "乙甲"[second]:
        results["一致"] += 1
    else:
        results["翻转"] += 1
print(dict(results))
old, new = [1, 1, 0, 0], [1, 0, 1, 1]
delta = sum(b - a for a, b in zip(old, new)) / len(old)
print("配对平均差", delta)
assert results == {"一致": 2, "翻转": 1, "涉及平局": 1}
assert delta == 0.25
