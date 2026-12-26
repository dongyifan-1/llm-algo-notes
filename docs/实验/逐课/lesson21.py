from math import isclose

def objective(ratio, adv, eps=0.2):
    bounded = min(1+eps, max(1-eps, ratio))
    return min(ratio*adv, bounded*adv)

for a in (1, -1):
    for r in (0.7, 1.0, 1.3):
        h = 1e-5
        slope = (objective(r+h, a)-objective(r-h, a))/(2*h)
        flat = (a > 0 and r > 1.2) or (a < 0 and r < 0.8)
        assert isclose(slope, 0 if flat else a, abs_tol=1e-7)
        print("优势", a, "比率", r, "目标", round(objective(r,a), 3),
              "斜率", round(slope))
