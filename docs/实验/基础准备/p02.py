rows = ["我喝茶", "他喝茶", "她喝茶", "我喝水"]
count = 0
for sentence in rows:
    if sentence[-1] == "茶":
        count = count + 1
    print(sentence, count)
print("比例", count / len(rows))
