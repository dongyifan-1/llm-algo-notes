from math import log, exp

labels = [0, 1]
def evaluate(rows):
    assert len(rows) == len(labels)
    hits = 0
    loss = 0
    for j in range(len(labels)):
        row = rows[j]
        assert abs(sum(row) - 1) < 1e-9
        target = labels[j]
        if row.index(max(row)) == target:
            hits = hits + 1
        loss = loss - log(row[target])
    average = loss / len(labels)
    print("准确率、损失、困惑度", hits / len(labels),
          round(average, 4), round(exp(average), 4))

evaluate([[0.6, 0.4], [0.4, 0.6]])
evaluate([[0.9, 0.1], [0.1, 0.9]])
