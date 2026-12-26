from math import sqrt

def dot(a, b):
    assert len(a) == len(b)
    total = 0
    for j in range(len(a)):
        total = total + a[j] * b[j]
    return total

x = [3, 4]
w = [2, 1]
length = sqrt(dot(x, x))
rms = length / sqrt(len(x))
scaled = []
for value in x:
    scaled.append(value / rms)
print("点积", dot(w, x))
print("长度与均方根", length, round(rms, 4))
print("缩放后", round(scaled[0], 4), round(scaled[1], 4))
print("新均方根", round(sqrt(dot(scaled, scaled) / len(x)), 4))
