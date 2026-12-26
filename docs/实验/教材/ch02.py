"""文本如何转换成数字。每个示例可以单独运行。"""


# 示例 1
from collections import Counter

texts = ["北京茶", "北京水", "南京茶"]

def count_pairs(rows):
    return Counter((x, y) for row in rows for x, y in zip(row, row[1:]))

before = count_pairs(texts)
(a, b), freq = before.most_common(1)[0]
# 在这个例子里，每句至多合并一次，且只会在开头合并
after = [[a+b, *s[2:]] if s.startswith(a+b) else list(s) for s in texts]
print(a+b, freq, after)
print(before["京", "茶"], count_pairs(after)["京", "茶"])
E = [(2, 1), (0, 1), (1, 1), (0, 2), (2, 0), (1, 0.5)]
print([E[i] for i in [0, 1, 2, 3, 4]])
