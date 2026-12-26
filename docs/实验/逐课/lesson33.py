from math import exp, isclose

scores = [1000., 999., 1002., 998., 1001.]
values = [1., 4., 2., 3., 9.]
def blocked(width):
    m, den, num = -float("inf"), 0., 0.
    for i in range(0, len(scores), width):
        block = scores[i:i+width]
        top = max(m, max(block))
        factor = exp(m-top)
        weights = [exp(s-top) for s in block]
        den = den*factor + sum(weights)
        num = num*factor + sum(w*v for w, v in zip(weights, values[i:i+width]))
        m = top
    return num/den

w = [exp(x-max(scores)) for x in scores]
expected = sum(a*b for a,b in zip(w, values))/sum(w)
for width in (1, 2, 3, 5):
    out = blocked(width)
    print("块宽", width, "结果", round(out, 6))
    assert isclose(out, expected, abs_tol=1e-12)
