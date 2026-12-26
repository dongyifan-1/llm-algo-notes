from math import isclose

gamma, alpha = 0.9, 0.5
start, checked = 2.0, 3.0
td = -1 + gamma*checked
mc = -1 + gamma*4
for lam in (0, 0.5, 1):
    target = (1-lam)*td + lam*mc
    print("混合系数", lam, "新起点", round(start+alpha*(target-start), 3))
for epoch in range(40):
    a = -1 + gamma*checked
    start += alpha*(a-start)
    checked += alpha*(4-checked)
    if epoch in (0, 1, 4, 39):
        print(epoch+1, round(start, 5), round(checked, 5))
assert isclose(start, mc, abs_tol=1e-8)
