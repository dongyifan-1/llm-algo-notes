layers, d, m, r = 12, 768, 10, 16
for kv in (768, 192):
    print("提示、前缀、适配器", m*d, 2*layers*m*kv, 2*layers*d*r)

readout = (2.0, -1.0)
prompt = [0.0, 0.0]
for step in range(11):
    pred = sum(w*x for w, x in zip(readout, prompt))
    if step in (0, 1, 10):
        print(step, "预测", round(pred, 5))
    grad = [(pred-1)*w for w in readout]
    prompt = [x-0.1*g for x, g in zip(prompt, grad)]
assert abs(pred-1) < 0.001 and readout == (2.0, -1.0)
