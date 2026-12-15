# Swarm v1 | CPU_SIM M0 and M1

15 December 2026 (MSK). Branch `alesha-pro/baremetal-swarm`. Base
`094b7ad6df33294cef7c4dde42788f6a184f21ab`. The input `SWARM_RFC.md`
was already untracked and was left untouched.

### Local code revisions and paths

- M0 `b70f006c0802f9b06eecc62627e5a4fcb13fbeb9`
- M1 `a6f9cc18947e7ebdca014285e5151b0d5b42bff0`

Paths below are relative to `00-engine/baremetal/`.

- Modified `Makefile`, `loader.asm`, `console.inc`, `data.inc`, `os/theme.inc`,
  `ui/tui_hud.inc`, `drivers/net_e1000/e1000.inc`, `net/eth_arp.inc`,
  `net/ipv4_icmp.inc`, `net/udp_dhcp.inc`.
- Added `swarm/slot_tps.inc`, `swarm/slot_state.inc`, `swarm/sim.inc`,
  `swarm/hmac.inc`, `swarm/config.inc`, `swarm/beacon.inc`,
  `swarm/net_state.inc`, `tests/native_swarm.asm`, `tests/test_swarm.py`,
  `tests/swarm_ci.py` and `SWARM_M0_M1_REPORT.md`.

All new guest and test sources are original MIT code under the repository
license. Host tools, OVMF, QEMU VGA ROM and offline reference inputs remain
external. No release or redistribution audit was performed.

## Reproduce on Linux x86-64

Run from `00-engine/baremetal` with KVM access, QEMU, OVMF, dosfstools and
mtools. Use a clean build directory for the first command. No GGUF, GSP,
model manifest, NVIDIA blob include, iPXE or guest OS is needed for SIM.

```sh
make SWARM_SIM=1
make test-swarm
make SWARM_SIM=1 NASMFLAGS=-DSWARM_CI
python3 -u tests/swarm_ci.py --seconds 600
```

The normal SIM image has discovery and HUD. The CI flag also enables
numbered Ethernet probes (experimental EtherType 0x88b5) and a compute
loop with service points. Run the script with assertions enabled.
The short run used `--seconds 8` before the final HUD and owner SOS change.

Host tools for the recorded run:

- NASM 2.15.05, GNU ld 2.38, Clang 19.1.7.
- QEMU 6.2.0 (1:6.2+dfsg-2ubuntu6.31), ovmf 2022.02-3ubuntu0.22.04.7.
- `OVMF_CODE_4M.fd` SHA-256 `9be5f162354721899002f2d4ae8417809e509fe7477f8c9f02d2acf7e3e37af3`.
- `OVMF_VARS_4M.fd` template SHA-256 `5d2ac383371b408398accee7ec27c8c09ea5b74a0de0ceea6513388b15be5d1e`.

## M0

The native harness uses the real compiler, bytecode interpreter, CRC32 and SHA-256.
A host builtin reaches UD2. The independent parser checks the entire byte span,
constructs the only legal sequence of instruction pairs and checks constant
divisors, dependency on x, and intermediate bounds. Each of two 66,048-byte
banks has 64-byte guards on both sides. The aligned qword publication is a
single exchange on the BSP. The zeroed argument word keeps snapshots stable.

| Gate | Observed |
|---|---|
| Injected A, generation 1 | 13 opcode/operand pairs, 104 bytes, IEEE CRC32 `c88fa686`, exactly 2475 mismatches at 25..2499 |
| B, generation 2 | 13 pairs, measured CRC32 `0fb6e337`, 2501/2501 forward and 2501/2501 reverse with data reset, 0 host calls |
| Public sample | 2501, 65535 and UINT64_MAX saturated before narrowing. All 2501 B outputs also compared through the public reader |
| Reject before publication | Wrong result, invalid expression, zero and x-dependent divisors, overflow, length, depth and operator limits, compiler rejection, bad VM PC (5), SYS, CALL, unknown opcode, both guards. Active pointer and SHA-256 of all 66,048 bytes unchanged |
| After publication | Damaged guard or code suppresses the sample. Explicit rollback re-publishes A with generation 3. Duplicate rollback fails |
| Native test exit | 0 |

The only seed is the local intentional defect, enabled on node 3 in the CI
configuration. The sample at 1250 is synthetic. The oracle compares the
result but never feeds the graph. Candidate fixtures live only in tests.
M0 exposes a single A-to-B publication and rollback. Remote authorization,
incident handling, live confirmation and HEALED belong to later phases.

### EFI images

| Image | SHA-256 |
|---|---|
| CPU_SIM | `b7a290c311220acd056111daa6005e728fc02b6dab1a29d474ba95082c820b65` |
| CPU_SIM with SWARM_CI | `9e9215294c3970696c8d755c1fe9e8738a84db9e214cbcda3258a1fae9eb51bb` |
| Ordinary EFI, before and after | `7fed3f8ffdcadb82c9900451e17f0e93f6e40dee3b233dce9c2ed29a1d298433` |
| Qwen35 EFI, before and after | `0f52663533954a277b6da79cfd877ebcbb2a59e0fd54df410171afe8b4b9d08b` |
| bmnet, before and after | `d03290cff7afdb80aea375e30bab660371d0473b956115fdfd180bbd173b365d` |
| bmload, before and after | `51fa7e40b204e904ef09356765a0876eec95645556fa566a06b71f39963bafc0` |

The CI PE has SizeOfImage `0x022b4000`, empty import directory, and slot
banks at image offsets `0x02292c80` and `0x022a2f00`. The linker-free
NASM build emits `build/swarm.d`. The include list and hashes are in the
run directory. The SIM build uses `loader.asm`, the real post-EBS runtime,
e1000, Tiny C and GOP primitives. BAR0 is unavailable. The CI gate checked
execution of the renderer by guest counters, without pixel capture.

### Baseline and regression commands

The baseline first failed (make exit 2) without the external NVIDIA source
tree used by the ordinary build. With that path set, NASM 2.15 rejected the
newer warning names `reloc-abs-dword` and `reloc-abs-qword` (exit 2).
Passing an empty EFI_RELOC_FLAGS worked. This is also needed on the base.
The command sequence below shows the working settings. All paths to external
inputs are local to the test host.

```sh
export PYTHONDONTWRITEBYTECODE=1
export NVIDIA=/mnt/nvme/projects/asm-llm/w3-baremetal-uefi/11-baremetal-uefi-gsp/build/open-gpu-kernel-modules-610.43.02
export BMLOAD_FILES=/mnt/ssd/models/qwen3-0.6b/gguf/Qwen3-0.6B-Q8_0.gguf
make build/test_tiny_c build/native_http_sec
python3 tests/test_tiny_c.py build/test_tiny_c
python3 tests/test_http_security.py build/native_http_sec
make test-net
make fuzz-replay FUZZ_CC=clang-19
make bmnet
make test-bmload
make all qwen35-efi bmload EFI_RELOC_FLAGS=
```

For the post-change offline suite, NASM also rejected the hard-coded
`-w-reloc-rel-dword` in the native harness rule. After the objects above
were built, these commands kept -Wall and -Werror and omitted only that
unsupported switch (Bash):

```sh
nasm -Wall -Werror -f elf64 tests/native.asm -o build/native.o
ld -z noexecstack -o build/native build/native.o build/{r610_rpc,radix3,vbios_fwsec,gmmu_v2}.o
make all qwen35-efi bmload bmnet verify test-bmload fuzz-replay EFI_RELOC_FLAGS= FUZZ_CC=clang-19
```

| Check | Base | Final |
|---|---|---|
| Ordinary EFI, Qwen35 EFI, bmnet and bmload builds | exit 0 | exit 0, identical hashes |
| Tiny C | 13 PASS | 13 PASS |
| HTTP security | 12 OK | 12 OK |
| test-net | exit 0 | exit 0 |
| test-bmload | 3 OK | 3 OK |
| ASan replay HTTP / JSON / DHCP / HTTP GET | 14 / 11 / 8 / 8 clean | 14 / 11 / 8 / 8 clean |
| Expanded offline verify | individual gates above | OFFLINE SUITE PASS, exit 0 |

Only the SIM guests were booted. No legacy slirp, PXE, real GPU or
passthrough tests were run.

## M1

The native test checked all seven RFC 4231 cases against independent
HMAC-SHA256 and checked the truncated vector. The literal 122-byte golden
frame covers the complete 80-byte payload, both checksums, port 41435,
wire order, and the decoded little-endian peer record. In KVM every outgoing
UDP frame was compared byte for byte to the host serializer, including the
HMAC over `SWM1-B` and the first 64 bytes. Role equals ID in v1.

Each process uses Q35, KVM, one host vCPU, 4096 MiB, standard VGA, its own
copy of VARS, a read-only boot FAT and e1000 with disabled NIC option ROM.
A stream socketpair per guest and an in-process L2 switch require no host
network interfaces. A per-guest read-only fw_cfg record in private tmpfs
contains SWC1, ID, membership mask, demo flag, reserved zero byte, run ID
and an ephemeral 32-byte group key. The group key authenticates membership
only. No HTTP keys, LIVE or model readiness are claimed. Peer boots come
from guest RDRAND. Deadline measurements use the post-EBS PM-calibrated TSC.

| KVM gate | Observed |
|---|---|
| Boot | All five guests logged post-EBS and READY after checking 8086:100E |
| Start 3, 1 | 1.0269 s from last READY until both serial snapshots showed one SEEN, no self |
| Start 2, 1, 3 | 1.0269 s until all three snapshots showed two SEEN, no self |
| Rejection | Duplicate, foreign run, mismatched MAC, bad length, bad tag, zero UDP checksum, bad IP checksum and self left seen_ms at 1272 |
| Pause and resume | STALE at age 3000 ms, OFFLINE at 6000 ms. Higher seq on original boot restored SEEN |
| Changed boot | REJOIN_REQUIRED. Old boot could no longer refresh the record |

The host times above include serial reporting lag. The age transition times
were recorded inside the guest. The permutations tested are listed explicitly.

### RX under load

Every 160 ms each guest receives 16 frames from each of two source lanes,
including actual beacons, for a total burst of 32 and 200 frames/s. Other
frames carry a numbered 64-byte L2 test pattern generated by the host switch.
A synthetic 32-slice compute job polls every 2 ms and the normal loop also
renders the HUD. The host freezes delivery around counter snapshots. The
timed interval excludes those bookends. DD counts include bad descriptors.
RXO counts read-to-clear interrupt observations, not individual dropped
packets. Loss is measured separately against the switch and sequence stream.
The peak is descriptors recycled in one drain. Gap percentiles and maxima
are measured since READY through the last normal snapshot.


The first full run exited 1 at the extra no-residual assertion. On node 1
all 120,000 frames arrived with no RXO and a 21 ms max gap, but the DD
recheck found a ready descriptor once. The old loop deferred it until the
next service point. The trace cannot distinguish a concurrent arrival from
an elapsed budget. The final code retries RX while the original 128-descriptor
and 4 ms limits allow. It counts rechecks separately and still requires zero
remaining work at the end of a normal drain. The runner now logs all nodes
before evaluating assertions. The initial failure is retained in `kvm`.

### Final KVM results

The rerun at the M1 revision exited 0 (`KVM PASS 600`). Over 600.0 s the
switch sent 3750 bursts per VM. Across the three receivers all 360,000
offered frames matched DD recycling and received frame counts. Each node
received 118,800 numbered frames plus 1,200 authenticated broadcasts.

| Node | Offered / DD / received | Loss | RXO | Bad / TX busy | Rechecks / residual | Peak | p99 / max gap (ms) | HUD redraw delta |
|---|---|---:|---:|---|---|---:|---|---:|
| 1 | 120000 / 120000 / 120000 | 0 | 0 | 0 / 0 | 1 / 0 | 32 | 2 / 9 | 4672 |
| 2 | 120000 / 120000 / 120000 | 0 | 0 | 0 / 0 | 0 / 0 | 32 | 2 / 15 | 4672 |
| 3 | 120000 / 120000 / 120000 | 0 | 0 | 0 / 0 | 0 / 0 | 32 | 2 / 10 | 4672 |

Both probe and beacon sequence gaps were zero. The switch then exercised
node 1 separately with 50,001 probes, including the recovery marker.
42,859 were dropped on switch backpressure and 43,203 were missing end to
end. The guest reported 123 discontinuities and 46 RXO observations. It
received the final marker and resumed SEEN with node 3 at sequence 604.
These deliberate losses are excluded from the table.

### Evidence and cleanup

The rig run directory is
`/mnt/nvme/projects/baremetal-swarm-ci/runs/20261214T233139Z-f13d0b64/`.
It retains only the run note, text logs and hashes. Relevant files:

- `baseline`, `regression.txt`, `regression-final.txt`, `native-final.txt`
- `swarm.d`, `include-final.sha256` (39 inputs), `ci-final.sha256` (CI EFI and tests)
- `smoke`, `kvm` (first full run), `kvm-final` (final full run)
- SHA-256 of `kvm-final` is `afb870faa080e9ad5135d0ae5e3c536159c68885f5217a06a9e384b7218f5989`.

All five final QEMU processes exited 0 on termination. The runner reaped
the earlier groups as well. A process check found no remaining VM for this
run. The temporary FAT, per-VM VARS and configuration files went away with
the private tmpfs directory. The staged source and build trees were removed.
There were no GPU operations, VFIO assignments, driver changes, host bridges,
firewall edits, pushes or PRs.
