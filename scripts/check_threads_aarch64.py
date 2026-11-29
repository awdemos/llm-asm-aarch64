import struct, subprocess

raw = subprocess.check_output(["build/arm64/test_threads"])
vals = struct.unpack("<4f", raw)
# 32 elements x q=127 x w=127 x scale_w=1.0 x scale_x=(1/127) = 4064.0
assert all(v == 4064.0 for v in vals), vals
print("thread pool ok:", vals)
