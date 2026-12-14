# SPDX-License-Identifier: MIT
import ctypes as c
import hashlib
import struct
import zlib

lib = c.CDLL('build/libswarm.so')
lib.slot_sample.argtypes = [c.c_uint64]
lib.slot_sample.restype = c.c_int64
lib.slot_replace.argtypes = [c.c_char_p, c.c_size_t]
active = c.c_void_p.in_dll(lib, 'active_bank')
inject = c.c_ubyte.in_dll(lib, 'slot_inject')


def snapshot():
    return active.value, hashlib.sha256(c.string_at(active.value, 66048)).digest()


def check_code():
    data = c.string_at(active.value, 66048)
    n, end, *pcs = struct.unpack_from('<7i', data, 65536)
    assert end == 16 and pcs == [-1]*4 + [0]
    code = data[:n*8]
    gen, crc, sha, forward, reverse = struct.unpack_from('<II32sII', data, 65856)
    assert hashlib.sha256(code).digest() == sha and zlib.crc32(code) == crc
    print(f'gen={gen} ops={n} crc={crc:08x} forward={forward} reverse={reverse}')
    return list(struct.iter_unpack('<ii', code)), gen, crc, forward, reverse


assert lib.slot_seed() == 1
ops, gen, crc, _, _ = check_code()
assert (gen, crc) == (1, 0xc88fa686)
assert ops == [(13,8),(14,-4),(3,-4),(5,0),(4,0),(1,2500),(32,0),
               (4,0),(1,100),(31,0),(16,0),(1,0),(16,0)]
a = snapshot()
bad = [x for x in range(2501) if lib.slot_sample(x) != x//25]
assert bad == list(range(25,2500))
print('defect mismatches', len(bad))
for x in [2501, 65535, 2**64-1]:
    assert lib.slot_sample(x) == 100
valid = b'(x * 100) / 2500'
for expr in (b'', b'x / 2500 * 100', b'x', b'0*x', b'1/x', b'x/0', b'x/(1/2)',
             b'x * 4097', b'x*01', b'x*2*2*2*2*2', b'x*4096*4096', b'x*x',
             b'x/*1*/', b'x\x00/25', b'x/25;}', b'x / 2 5', b'((((x))))', valid.ljust(65)):
    assert not lib.slot_replace(expr, len(expr)), expr
    assert snapshot() == a
for mode in [1,2,3,4,5+17,5+15,5+99]:
    inject.value = mode
    assert not lib.slot_replace(valid, len(valid))
    if mode == 2:
        assert c.c_int.in_dll(lib, 'slot_vm_error').value == 5
    assert snapshot() == a
inject.value = 0
assert lib.slot_replace(valid, len(valid))
assert active.value != a[0]
_, gen, crc, fwd, rev = check_code()
assert (gen, fwd, rev) == (2,2501,2501)
for x in range(2501):
    assert lib.slot_sample(x) == x//25
assert lib.slot_rollback() and active.value == a[0] and lib.slot_sample(1250) == 0
assert check_code()[1] == 3
assert not lib.slot_rollback()
expr = b'(((x / (50 / 2))))'
assert not lib.slot_replace(expr, len(expr))
expr = b'((x / (50 / 2)))'.ljust(64)
assert lib.slot_replace(expr, len(expr))
print('slot PASS, host calls=0 (UD2 trap)')
