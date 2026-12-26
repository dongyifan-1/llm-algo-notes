def clean(text):
    text = text.strip()
    return text.rstrip("。").strip()

rows = ["茶", " 茶 ", "水", "茶。", "  "]
counts = {}
missing = 0
for raw in rows:
    name = clean(raw)
    assert clean(name) == name
    if name == "":
        missing = missing + 1
    else:
        counts[name] = counts.get(name, 0) + 1

valid = sum(counts.values())
assert valid + missing == len(rows)
print("各类次数", counts)
print("有效、空白", valid, missing)
if valid > 0:
    print("有效回答中茶的比例", counts.get("茶", 0) / valid)
