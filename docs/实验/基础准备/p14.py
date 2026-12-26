from math import exp, log

train = [[1, 1], [1, 1], [1, 1], [1, 0],
         [-1, 1], [-1, 0], [-1, 0], [-1, 0]]
valid = [[1, 1], [1, 1], [1, 0], [-1, 1], [-1, 0], [-1, 0]]

def predict(w, x):
    return 1 / (1 + exp(-w * x))

def report(w, rows):
    loss = 0
    hits = 0
    for x, y in rows:
        p = predict(w, x)
        loss = loss - y * log(p) - (1 - y) * log(1 - p)
        if int(p >= 0.5) == y:
            hits = hits + 1
    return loss / len(rows), hits

rate = 0.8
w = 0.0
for step in range(41):
    if step in (0, 1, 5, 10, 40):
        train_loss, train_hits = report(w, train)
        val_loss, val_hits = report(w, valid)
        print(step, round(w, 4), round(predict(w, 1), 4),
              round(train_loss, 4), round(val_loss, 4), val_hits)
    if step < 40:
        grad = 0
        for x, y in train:
            grad = grad + (predict(w, x) - y) * x
        w = w - rate * grad / len(train)
assert len(train) == 8 and len(valid) == 6
