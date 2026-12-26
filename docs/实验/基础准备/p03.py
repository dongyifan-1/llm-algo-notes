rows = [["茶", "茶"], ["水", "茶"], ["茶", ""], ["水", "水"]]
correct = 0
wrong = 0
missing = 0
for row in rows:
    if row[1] == "":
        missing = missing + 1
    elif row[1] == row[0]:
        correct = correct + 1
    else:
        wrong = wrong + 1

answered = correct + wrong
assert answered + missing == len(rows)
print("答对、答错、未答", correct, wrong, missing)
if len(rows) > 0:
    print("全量准确率", correct / len(rows))
    print("覆盖率", answered / len(rows))
if answered > 0:
    print("已答题准确率", round(correct / answered, 3))
else:
    print("没有已答题，无法计算已答题准确率")
