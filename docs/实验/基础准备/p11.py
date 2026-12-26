def loss(w):
    return (2 * w + 1 - 5) ** 2

rate = 0.1
w = 1.0
for step in range(5):
    print("步数、参数、损失", step, round(w, 6), round(loss(w), 6))
    if step < 4:
        grad = 8 * (w - 2)
        w = w - rate * grad
