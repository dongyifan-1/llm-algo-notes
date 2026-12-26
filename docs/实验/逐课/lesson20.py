from math import exp, log, isclose

def win(a, b):
    return 1/(1+exp(b-a))

votes = [1]*8 + [0]*2
a = b = 0.0
for t in range(120):
    p = win(a, b)
    grad = sum(p-v for v in votes)/len(votes)
    a -= 0.4*grad
    b += 0.4*grad
    if t in (0, 9, 119):
        print(t+1, "分差", round(a-b, 4), "胜率", round(win(a,b), 4))
assert isclose(a-b, log(4), abs_tol=1e-5)
assert isclose(win(a,b), win(a+10,b+10))
assert a+b == 0
