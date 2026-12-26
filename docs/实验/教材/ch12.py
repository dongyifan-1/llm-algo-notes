"""价值函数与价值学习。每个示例可以单独运行。"""


# 示例 1
def update(next_values, terminal=False):
    future = 0 if terminal else max(next_values)
    target = -0.1 + 0.9 * future
    return round(0.5 + 0.2 * (target - 0.5), 3)

print(update([0.8, 0.4]))
print(update([0.4]))  # 实际只选了估值 0.4 的动作
print(update([], terminal=True))
