def neuron(x, w, bias):
    z = x[0] * w[0] + x[1] * w[1] + bias
    return max(0, z)

def forward(x, bias):
    h1 = neuron(x, [1, -1], bias)
    h2 = neuron(x, [-1, 1], bias)
    score = 2 * h1 - h2
    return [h1, h2, score]

bias = -1
for x in [[3, 1], [1, 3], [2, 2]]:
    print("输入", x, "隐藏值与分数", forward(x, bias))
