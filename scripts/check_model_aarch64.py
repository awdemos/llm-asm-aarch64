import struct, subprocess

raw = subprocess.check_output(
    ["build/arm64/test_model", "models/qwen3-0.6b-q8_0.asmbin"])
v = struct.unpack("<10Q", raw)
expected = (1024, 3072, 28, 16, 8, 151936, 524287, 643469504, 1, 4)
assert v == expected, v
print("model header ok:", v)
