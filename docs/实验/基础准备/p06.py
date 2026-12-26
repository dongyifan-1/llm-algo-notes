def dot(a, b):
    assert len(a) == len(b)
    result = 0
    for j in range(len(a)):
        result = result + a[j] * b[j]
    return result

queries = [[2, 1], [0, 1]]
keys = [[3, 4], [4, 1], [1, 5]]
scores = []
for q in queries:
    row = []
    for k in keys:
        row.append(dot(q, k))
    scores.append(row)
print("得分", scores)
print("行数、列数", len(scores), len(scores[0]))
assert len(scores) == len(queries)
assert len(scores[0]) == len(keys)
