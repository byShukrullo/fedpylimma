import time, numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess

# voom-uslubi ma'lumot: ~20000 gen, mean-variance trend
np.random.seed(42)
G = 20000
x = np.sort(np.random.uniform(0, 15, G))          # mean log-count
y = np.sqrt(np.abs(2.0 - 0.1*x + np.random.randn(G)*0.3))  # sqrt(sigma)

def run(delta, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        lowess(y, x, frac=0.5, delta=delta, return_sorted=True)
        ts.append(time.perf_counter() - t0)
    return np.mean(ts)

t_off = run(0.0)                     # delta o'chiq (statsmodels default)
t_on  = run(0.01 * (x.max()-x.min())) # R kabi delta
print(f"genes = {G}")
print(f"delta=0 (off)         : {t_off:.2f} s")
print(f"delta=0.01*range (on) : {t_on:.3f} s")
print(f"speedup               : {t_off/t_on:.0f}x")
