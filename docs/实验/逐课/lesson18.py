from math import isclose

def gae(rewards, values, done, lam, gamma=1.0):
    assert len(values) == len(rewards)+1 and len(done) == len(rewards)
    adv = [0.0]*len(rewards)
    future = 0.0
    for t in reversed(range(len(rewards))):
        keep = 1-int(done[t])
        delta = rewards[t]+gamma*keep*values[t+1]-values[t]
        future = delta+gamma*lam*keep*future
        adv[t] = future
    return adv

for lam in (0., 0.5, 1.):
    a = gae([0,0,1,9], [0.4,0.5,0.8,2,0], [0,0,1,1], lam)
    print(lam, [round(v, 3) for v in a])
    assert isclose(a[2], 0.2)
assert isclose(a[0], 0.6)
