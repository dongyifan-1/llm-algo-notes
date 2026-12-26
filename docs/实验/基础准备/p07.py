def describe(outcomes):
    mean = 0
    mass = 0
    for reward, prob in outcomes:
        assert 0 <= prob <= 1
        mean = mean + reward * prob
        mass = mass + prob
    assert abs(mass - 1) < 1e-9
    variance = 0
    for reward, prob in outcomes:
        variance = variance + prob * (reward - mean) ** 2
    return [mean, variance]

print("直接回答", describe([[1, 1.0]]))
print("先检查", describe([[0, 0.5], [2, 0.5]]))
