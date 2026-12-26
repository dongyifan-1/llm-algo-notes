"""大语言模型的工作原理。每个示例可以单独运行。"""


# 示例 1
tokens = list("北京是中国的首都")
X, Y = tokens[:-1], tokens[1:]
for i, answer in enumerate(Y):
    print("".join(X[:i+1]), answer)
assert len(Y) == 7 and Y[-1] == "都"


# 示例 2
from math import log

for p in (0.4, 0.9):
    print(f"{p:.0%}  {-log(p):.4f}")
