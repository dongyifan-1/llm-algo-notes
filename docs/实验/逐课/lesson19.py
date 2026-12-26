from math import tanh, isclose

def value(z):
    return 1-(tanh(z)-0.6)**2

theta = 0.0
eps = 1e-5
for i in range(100):
    a = tanh(theta)
    grad = 2*(0.6-a)*(1-a*a)
    numerical = (value(theta+eps)-value(theta-eps))/(2*eps)
    assert isclose(grad, numerical, abs_tol=1e-8)
    if i in (0, 1, 10, 99):
        print(i, "动作", round(a, 5), "价值", round(value(theta), 5))
    theta += 0.1*grad
q1, q2 = 1.4, 0.9
print("两个目标", round(0.9*q1, 3), round(0.9*min(q1,q2), 3))
assert abs(tanh(theta)-0.6) < 0.001
