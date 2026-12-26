from collections import defaultdict, Counter

# 题号、两个加数、提交答案、解法类别
rows = [("甲", 2,3,5,"短")]*6 + [("甲",2,3,5,"长"),
        ("乙",7,8,15,"长"), ("乙",7,8,16,"短"), ("丙",8,9,18,"长")]
accepted = defaultdict(list)
for key, x, y, answer, style in rows:
    if x+y == answer:
        accepted[key].append(style)
raw = [s for group in accepted.values() for s in group]
clean = [s for group in accepted.values() for s in dict.fromkeys(group)]
print("缺少示范", sorted({r[0] for r in rows}-set(accepted)))
for data in (raw, clean):
    print(dict(Counter(data)), "长解法比例", round(data.count("长")/len(data), 3))
assert len(raw) == 8 and len(clean) == 3
assert "丙" not in accepted
