from math import log, isclose

segments = [["问饮", "茶", "停"], ["问食", "米", "饭", "停"]]
tokens = [t for seq in segments for t in seq]
part = [i for i, seq in enumerate(segments) for _ in seq]
pos = [j for seq in segments for j in range(len(seq))]
visible = [[int(b == c and j <= i) for j, c in enumerate(part)]
           for i, b in enumerate(part)]
for t, row in zip(tokens, visible):
    print(t, "".join(map(str, row)))

# 每个问题只占一个符号，段内其他位置全计分
pairs = [(i-1, i) for i in range(1, len(tokens)) if pos[i] > 0]
probs = [0.8, 0.9, 0.4, 0.5, 0.9]
assert len(pairs) == len(probs) and sum(visible[3]) == 1
assert all(part[i] == part[j] for i, j in pairs)
losses = [-log(p) for p in probs]
loss = sum(losses) / len(pairs)
print("配对", pairs)
print("平均损失", round(loss, 4))
assert isclose(loss, -log(0.8*0.9*0.4*0.5*0.9)/5)
