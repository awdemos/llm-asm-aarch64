import sys, numpy as np
a = np.fromfile(sys.argv[1], np.float32)
b = np.fromfile(sys.argv[2], np.float32)
n = min(len(a), len(b))
a, b = a[:n], b[:n]
d = np.abs(a - b)
rel = d / (np.abs(b) + 1e-6)
print(f"n={n} max_abs={d.max():.3e} max_rel={rel.max():.3e} mean_abs={d.mean():.3e}")
print("PASS" if d.max() < 1e-3 else "FAIL")
