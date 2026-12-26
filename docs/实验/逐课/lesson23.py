from math import exp, log1p, isclose

beta, ref = 0.5, 0.0
def loss(z):
    t = -beta*(z-ref)
    return max(0, t)+log1p(exp(-abs(t)))

z = 0.0
assert isclose(loss(z), log1p(1))
for step in range(21):
    grad = -beta/(1+exp(beta*(z-ref)))
    h = 1e-5
    assert isclose(grad, (loss(z+h)-loss(z-h))/(2*h), abs_tol=1e-8)
    if step in (0, 1, 5, 20):
        print(step, "优选生成概率", round(1/(1+exp(-z)),4),
              "损失", round(loss(z),4), "梯度", round(grad,4))
    z -= 0.5*grad
assert loss(z) < loss(ref)
