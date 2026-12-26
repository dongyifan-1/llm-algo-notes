def slots(lengths, page):
    return sum((t + page - 1) // page * page for t in lengths)

print("预留、分页、实际", 2 * 16, slots([5, 10], 4), 5 + 10)
active = {"甲": 2, "乙": 3}
prompt = 9
chunks = []
while prompt:
    batch = list(active)
    assert len(batch) <= 4
    chunk = min(4 - len(batch), prompt)
    chunks.append(chunk)
    prompt -= chunk
    print("解码", "".join(batch) or "无", "丙读入", chunk, "还剩", prompt)
    for name in batch:
        active[name] -= 1
        if not active[name]:
            del active[name]
assert chunks == [2, 2, 3, 2]
assert slots([5, 10], 4) == 20
