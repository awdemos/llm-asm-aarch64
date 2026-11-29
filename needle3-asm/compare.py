import sys, numpy as np
a = np.fromfile(sys.argv[1], np.float32)
b = np.fromfile(sys.argv[2], np.float32)
n = min(len(a), len(b))
a, b = a[:n], b[:n]
d = np.abs(a - b)
scale = np.abs(b).max()
rel = d.max() / (scale + 1e-30)
print(f"n={n} max_abs={d.max():.3e} scale={scale:.3e} rel_to_scale={rel:.3e} mean_abs={d.mean():.3e}")
# pass on absolute tolerance for small-magnitude tensors, else relative-to-scale
print("PASS" if (d.max() < 1e-3 or rel < 1e-5) else "FAIL")