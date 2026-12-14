# SPDX-License-Identifier: MIT
import ctypes as c
import hashlib
import hmac
import struct
import zlib

if not __debug__:
    raise SystemExit('Enable assertions')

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
# Literal golden Ethernet frame. Key 00..1f, run 00..0f and boot
# 0102030405060708 are test vectors only. No dependency on the CI serializer.
golden = bytes.fromhex(
    'ffffffffffff02535700000308004500006c00014000401130270a4d000dffffffff'
    'a1dba1db00580c0d'
    '53574d3101020302000102030405060708090a0b0c0d0e0f0102030405060708'
    '00000000000000010a4d000d0253570000031f900065000c00000001c88fa686'
    '6cfba67cbeb48f2f11954f9b5b1ba7cd')
assert lib.test_sw_tx() == len(golden) == 122
assert bytes((c.c_ubyte*122).in_dll(lib, 'net_tx_frame_buf')) == golden
lib.test_sw_rx.argtypes = [c.c_char_p, c.c_int]
lib.test_sw_rx.restype = None
lib.test_sw_rx(golden, len(golden))
peers = (c.c_ubyte*384).in_dll(lib, 'peer_table')
owner = bytes(peers[256:])
assert bytes(peers[:256]) == bytes(256)
assert struct.unpack_from('<BBBx4s6sHQQ', owner) == (
    3,1,2,bytes.fromhex('0a4d000d'),bytes.fromhex('025357000003'),8080,0x0102030405060708,1)
assert struct.unpack_from('<IIHH', owner, 64) == (1,0xc88fa686,101,12)
lib.test_sw_rx(golden, len(golden))
assert bytes(peers[256:332]) == owner[:76] and peers[332] == 1
print('golden beacon PASS 80 B / Ethernet 122 B, peer LE fields and duplicate')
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
# Active guard / digest failure suppresses rendering and cannot execute SYS.
for offset in (-1, 66048, 0):
    cell = c.c_ubyte.from_address(active.value+offset)
    old = cell.value
    cell.value = 17 if offset == 0 else old^1
    assert lib.slot_sample(1250) == -1
    cell.value = old
assert lib.slot_rollback() and active.value == a[0] and lib.slot_sample(1250) == 0
assert check_code()[1] == 3
assert not lib.slot_rollback()
expr = b'(((x / (50 / 2))))'
assert not lib.slot_replace(expr, len(expr))
expr = b'((x / (50 / 2)))'.ljust(64)
assert lib.slot_replace(expr, len(expr))
print('slot PASS, host calls=0 (UD2 trap)')

# RFC 4231 section 4, including truncation, long key and multi-block data.

vectors = [
    (b'\x0b'*20, b'Hi There'),
    (b'Jefe', b'what do ya want for nothing?'),
    (b'\xaa'*20, b'\xdd'*50),
    (bytes(range(1,26)), b'\xcd'*50),
    (b'\x0c'*20, b'Test With Truncation'),
    (b'\xaa'*131, b'Test Using Larger Than Block-Size Key - Hash Key First'),
    (b'\xaa'*131, b'This is a test using a larger than block-size key and a larger '
                  b'than block-size data. The key needs to be hashed before being '
                  b'used by the HMAC algorithm.'),
]
lib.swarm_hmac.argtypes = [c.c_char_p, c.c_size_t, c.c_char_p, c.c_size_t, c.c_void_p]
for i, (key, msg) in enumerate(vectors, 1):
    out = c.create_string_buffer(32)
    lib.swarm_hmac(key, len(key), msg, len(msg), out)
    assert out.raw == hmac.digest(key, msg, 'sha256'), i
    if i == 5:
        assert out.raw[:16].hex() == 'a3b6167473100ee06e0c796c2955552b'
print('RFC 4231 PASS 7/7')
