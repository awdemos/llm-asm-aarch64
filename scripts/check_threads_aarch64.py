import struct
import subprocess
import sys


def main() -> None:
    raw = subprocess.check_output(["build/arm64/test_threads"])
    if len(raw) != 16:
        raise AssertionError(f"expected 16 output bytes, got {len(raw)}: {raw!r}")
    vals = struct.unpack("<4f", raw)
    assert all(v == 32.0 for v in vals), vals
    print("thread pool ok:", vals)


if __name__ == "__main__":
    main()
