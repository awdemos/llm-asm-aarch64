# SWM1 CPU_SIM | M2 and M3

15 December 2026 MSK. Branch `alesha-pro/baremetal-swarm`, starting at
`942a21a` (M0 `b70f006`, M1 `a6f9cc1`). Local changes only.

* M2 `85e7cdabb70e387d4aa22d5d48362818ba81f652` adds full-duplex HTTP,
  authentication, status, bounded messages, owner report and patch staging.
* M3 `c713296802959cac0d74652b41c03c1bc72647ea` adds the doctor, witness,
  owner job, display, QMP tests and the integration corrections below.
* This report is a separate documentation commit. The input
  `SWARM_RFC.md` remains untracked.

## Scope and paths

Paths relative to `00-engine/baremetal` except the root security policy.

* Modified `Makefile`, `loader.asm`, `net/ipv4_icmp.inc`, `net/tcp.inc`,
  `os/wm_split.inc`, `ui/tui_hud.inc`, `swarm/beacon.inc`, `swarm/config.inc`,
  `swarm/net_state.inc`, `swarm/sim.inc`, `swarm/slot_tps.inc`,
  `tests/native_swarm.asm`, `tests/swarm_ci.py`, `../../SECURITY.md`.
* Added `swarm/codec.inc`, `swarm/http.inc`, `swarm/jobs.inc`,
  `swarm/messages.inc`, `swarm/repair.inc`, `swarm/rpc.inc`, `swarm/view.inc`,
  `tests/swarm_rpc.py`, `tests/swarm_repair.py`, `tests/test_swarm_http.py`
  and `SWARM_M2_M3_REPORT.md`.

New source is original MIT code under the repository license. The swarm
image uses NASM, the project TCP/IPv4 code, SHA-256, compiler, interpreter
and GOP. No guest OS, runtime library, external stack or model file.
One vCPU and 4096 MiB per Q35 guest with KVM, OVMF 4M, VGA, direct e1000
with `romfile=`, individual VARS, private fw_cfg and an in-process switch
on stream socketpairs. QEMU, OVMF and the host tools are external.
There was no GPU, driver, VFIO, TAP, bridge, firewall or host routing change.
No release licensing audit or hardware qualification was attempted.

## Reproduction

Linux x86-64 with KVM. Run with Python assertions enabled, Pillow for
screenshots, NASM 2.15.05 and the M0/M1 host prerequisites.

```sh
make SWARM_SIM=1
make test-swarm
make SWARM_SIM=1 NASMFLAGS=-DSWARM_CI
python3 -u tests/swarm_ci.py --seconds 600
python3 -u tests/swarm_rpc.py
python3 -u tests/swarm_rpc.py --segments
python3 -u tests/swarm_rpc.py --isolation
python3 -u tests/swarm_repair.py --nodes 2 --repeat 10
python3 -u tests/swarm_repair.py --nodes 3 --repeat 10
python3 -u tests/swarm_repair.py --nodes 3 --cases 0 --screens "$OUTPUT"
```

Set OUTPUT outside the source tree. The matrix used six concurrent
invocations, splitting each size into case groups `0 4 8`, `1 3 6`,
`2 5 7` with independent cold boots, keys and L2 switches.
The host generates fresh secrets and observes the wire. Only guest 1
chooses formulas. The synthetic CPU_SIM input is 1250 tenths of a
token/s, from a periodic guest sampler. This is a test of the display
and protocol, with no measurement of actual model performance.

## M2

A separate active-open state machine shares the server segment encoder,
decoder and checksum path in `net/tcp.inc`. It keeps a bounded lane per
destination instead of waiting inside the blocking bmload client.
Each lane reserves one outstanding request, one contiguous reply buffer
and typed pending work for replies, local asks, incident operations and
coalesced status. There is no unbounded general request FIFO. The server
uses a disjoint tail of each existing TX area for unsent bytes. Its only
owner is the TCB. The SIM dispatcher does not enter ordinary inference,
app tools or a blocking close. COM1 digits 1 through 3 address a PING
to a LIVE neighbor. The only automatic answer is PONG. A reply cannot
schedule another answer or a doctor job. The CI driver issues asks after
a 5000 ms guest cooldown. The timeout for an outstanding answer is 10 s.

SWC2 has 153 bytes including ID, mask, fault flag, mode, run ID, discovery
key, three 32-byte key slots and CI selector. Self and absent slots must
be zero. Mode 0 selects M1, 1 polling, 2 the CI chat load and 3 explicit
single-incident arm on node 3. Only a signed status response upgrades a
peer to LIVE. SWM1 uses a strict fixed header order, exact paths, bounded
JSON schemas, pair HMAC and request digest binding. A repeated sequence
with the same digest receives the cached bytes. A repeated patch with a
new sequence must match the saved body digest to receive its old ticket.
Ordinary HTTP remains in ordinary profiles. SIM exposes only swarm routes,
without a bearer fallback, CORS, remote tools or ordinary chat.

### Load and recovery

* The first short run exposed an incorrect host expectation of four
  records per round per node. Two peers and both directions mean eight.
  The first unpaced 100-round run failed the A4 burst check on 3 to 1.
  Both results are excluded. The switch now enforces an independent
  100 frames/s, burst 16 bucket per source and receiver, including ACK
  and broadcast, then checks delivery times.
* With A4 enforced, `m2-final` reached all LIVE in 1.0323 s after last
  READY. Each of 1-2, 1-3, 2-1, 2-3, 3-1 and 3-2 had 100 asks, 100 replies
  and 200 accepted messages. All three journals counted 800 entries.
  1502 status responses, p99 9.145 ms, max 104.485 ms from SYN to signed
  response on the switch. No false OFFLINE, retransmitted RPC or unmatched
  reply. The first asks happened at different times in that run.
* In `load-full` the switch held the first real ask until a real
  reverse ask arrived on each pair. All three pairs crossed, with a
  maximum hold of 180.676 ms. LIVE in 1.0297 s. Same complete 6 x 100
  counts, zero retries, zero false OFFLINE, zero unmatched replies and
  800 records per guest. For 1502 status transactions the switch measured
  p99 8.987 ms and max 180.658 ms from SYN to response, p99 18.058 ms
  and max 186.020 ms through client FIN. Max drain gaps 6/6/8 ms.
  No reply caused generation. Only the ask handler can enqueue PONG,
  and the CI chat mode excludes incident jobs.
* The long runs used the integrated HUD and sliced compute loop prior to
  the final local COM1 changes. The final CI image also passed a three-round
  test with all three pairs crossed, LIVE 1.0287 s, 42 responses, maximum
  111.136 ms to data and 116.018 ms to FIN. The polling loop services I/O
  between 32 synthetic 2 ms slices. This does not measure a GPU forward pass.
* In `isolate-final`, the switch dropped a handshake ACK and cut 1-3.
  Node 1 continued to observe 2 LIVE, with peak drain gap 5 ms. After
  cutting all delivery with a pending connection, every guest reported
  zero server TCBs by 6.157 s. With RDRAND hidden, the guest stopped at
  OFFLINE before READY. The 30 s partial-request timeout is also exercised
  by advancing the native TCB age, separately from this wall-clock result.
* `segments` split one real GET into 193 one-byte payloads and the response
  into 21 pieces around CRLF. All LIVE in 1.0323 s, zero RPC retries.
  This fragmentation test is separate from the A4 latency population.

### Native checks

`test-swarm` exited 0. Seven RFC 4231 cases, golden beacon, compiler and
bank tests passed. HTTP checked all prefixes of a 512-byte request, the
513-byte rejection, 768-byte invalid JSON reaching schema rejection in an
exact 1280-byte request, 769 and 1281 byte rejection, unsigned overflow,
duplicates, Host/IP, method, query, wrong type, lengths, control bytes and
invalid UTF-8. A mutation at every byte of a signed ask caused no job.
Wrong pair key, valid witness signature on doctor-only paths, old counter,
changed digest, wrong boot, unarmed or expired incident, wrong base and
attempt all left staging untouched. A second delivery of the accepted
patch did not consume another attempt. Maximum u64 sample, rate and gap
fields fit a 575-byte status. Native Ethernet tests cover segmented and
ACK-with-body delivery, zero window and reopening, early FIN, RST, tuple
reuse and idle eviction. The tests are finite protocol cases, not a
formal proof of the parser or TCP implementation.

## M3

The first integration batch exposed a directional LIVE race. A doctor
could receive the one-shot SOS before completing its own status check.
The owner now waits for an authenticated fault read before sending the
addressed SOS. The discovery SOS and status initiate that read. Initial
failed runs are retained separately. The final matrix uses real local
COM1 cancellation (`!`) and drops both the initial patch ticket and
the acknowledgement of the post-publication result in the loss case.

The six final Python runs produced 180 distinct successful cold-boot
tests. All 450 QEMU exits were 0. No unexpected reset or exception was
observed. The outer shell summary exited 2 because its grep glob included
the screenshots directory. An independent recount restricted to the six
log files exited 0, checking unique runs, READY and reap counts, scenario
counts, retries and pixel heights.

| Case | 2 VM | 3 VM | Attempts | A to B | B to A | Result |
|---|---:|---:|---:|---:|---:|---|
| Valid first | 10/10 | 10/10 | 1 | 1 | 0 | HEALED |
| One incorrect | 10/10 | 10/10 | 2 | 1 | 0 | HEALED |
| Two incorrect | 10/10 | 10/10 | 3 | 1 | 0 | HEALED |
| Three incorrect | 10/10 | 10/10 | 3 | 0 | 0 | FAILED 107, no fourth |
| Doctor link cut at fetch | 10/10 | 10/10 | 0 | 0 | 0 | FAILED 106 |
| New authenticated boot beacon | 10/10 | 10/10 | 0 | 0 | 0 | REJOIN, FAILED 106 |
| Local cancellation after staging | 10/10 | 10/10 | 1 | 0 | 0 | FAILED 106 |
| Lost receipts, two RPC retries | 10/10 | 10/10 | 1 | 1 | 0 | HEALED |
| Inject failure after swap | 10/10 | 10/10 | 1 | 1 | 1 | FAILED 105 |

The disconnect test partitions 1 and 3 at the switch. The changed-boot
test supplies a valid new discovery record after partitioning, without
restarting the host. The rollback test forces the post-publication
failure branch in the CI guest. The rollback operation itself is real.

For incorrect arithmetic the first mismatch was x=25, expected 1, actual
0. Each subsequent try uses a new attempt after a signed fault receipt
and a 2 s wait. A 202 only stages work. The BSP checks at most 32 inputs
or a 1 ms slice before servicing I/O. Successful candidates passed 2501
forward and 2501 reverse calls, then the public reader and a new sample.
Generation 1 has CRC `c88fa686`. On success generation 2 has `0fb6e337`.
The rollback test republishes A at generation 3, CRC `c88fa686`, FAILED
code 105. A witness compares signed observations, sample generation, CRC
change and percentage. It has no access to the owner's memory.

Full SHA-256 over all 66048 bytes, also checked with native ctypes memory
reads and Python hashlib for A, B and republished A:

| Bank | SHA-256 |
|---|---|
| A before and through successful swap | `684b8d50060c1b83081f92c9a42ce46af2df7db5d41dffa6acb5927d5452bac3` |
| Empty B | `cf1cc8dd4cd12e47492694deec42bb220abab3309d4efe581741ff6430fe7de5` |
| B after success | `e73eafa86871a77b7cf9e217d9a63a47572ef41a021c102df86165cb3400b3a6` |
| A after rollback, generation metadata changed | `2c8ed98274ad1c3c462263e84cc8c61de3783ab32fe3bd00fdd100883b8a3013` |

### GOP and artifacts

The owner in `capture` logged FAULT at 341 ms, PATCHING at 1826 ms, swap
at 1905 ms and HEALED at 1976 ms on its own clock. Sample IDs 14, 15, 16
span the transition. Both other nodes reported CRC 0fb6e337 via status.
At input x=1250, the last bar's framebuffer column x=1216 had 0 colored
pixels in both early frames, then exactly y=553..572 inclusive (20 px).
The 436 by 46 spark starts at (810,530). The 125.0 tok/s readout stayed
constant. QMP captured full-size 1280 by 800 screens sequentially in each
state. Each 3840 by 1080 PNG keeps these unchanged at y=140. The host adds
role labels and a footer built from the owner's serial event and elapsed
capture time. The three screens are not an atomic snapshot.

Mac directory `/Users/superalesha/dev/projects/agents/no-projects/frontier-ai-systems-2026-12/round4_2026-12-14/swarm_m3_screenshots/`, also holding nine original screens:

* `01_fault_3screen.png` SHA-256 `4c2d6f52405243e1540abbb888d5b8a57920100300722f502c850ed3c550ad52`
* `02_patching_3screen.png` SHA-256 `e6150f78cabef6fb73189337f3f8de37d7dd50f73b715b82ec4193b2da3a561d`
* `03_healed_3screen.png` SHA-256 `a410c835974e516137280ba49960200be010f28d5c18c38f513904615c7051e4`

### Memory and regressions

NASM listing for the CI image gives SizeOfImage `0x022c2000`, PE
SizeOfUninitializedData `0x022a6200` and an empty import directory.
The SIM-specific tail from os_theme at `0x02293088` through final page
alignment occupies 192376 bytes including Tiny C. From the first slot
guard to the last state byte the footprint is 165538 bytes. Banks start
at `0x02298c80` and `0x022a8f00`. A stack fill after EBS and scan after
the two-rejection repair observed 696/696/2752 bytes on nodes 1/2/3 of
the existing 65536 bytes. Maximum drain gaps there were 5/5/14 ms.
This is a measured high-water mark for the exercised CPU_SIM paths,
not a static upper bound on arbitrary nesting or an M4 inference stack.

* CI EFI SHA-256 `c9045b1a96d4fa7170fa2cd027a94b8f26e04dadb79b553910263e5f3062753c`.
* Non-CI SIM build `5c6c99388477bef3729b1fec761867a8c556b6de93a8a227afdd03e80e8d44ff`.
* The integrated HUD M1 rerun (`m1-final`, before the local COM1
  adjustment) exited 0. SEEN in 1.0296 s for 3,1 and 1.0323 s for 2,1,3.
  600.001 s with burst 32 and 200 frames/s. Each node received and
  recycled all 120000 offered frames. No errors, RXO, TX busy, sequence
  gaps or residuals. Drain p99 2 ms each, max 5/5/8 ms. In the separate
  overload 43092 of 50001 probes were lost and seq 604 recovered.
* Ordinary and Qwen35 EFI, bmnet and bmload SHA-256 all matched the
  M0/M1 report. Its external input paths, empty EFI_RELOC_FLAGS and
  native NASM 2.15 workaround were reused. `test-net`, Tiny C (13),
  HTTP security (12), `test-bmload` (3), offline verify, and clang-19
  fuzz-replay (14 HTTP, 11 JSON, 8 DHCP, 8 HTTP GET) exited 0.
* Stock `bmnet-test` and `bmload-test` each exited 0, including the
  expected corrupt-GGUF refusal. Those separate legacy QEMU/TCG tests
  use their existing firmware SNP option ROM and userspace slirp with
  loopback. No ROM or slirp was added to any swarm guest.

Evidence directory `/mnt/nvme/projects/baremetal-swarm-ci/runs/20261215T000617Z-b0edafb0/`.
Relevant artifacts are the six `release-[23]-[012]` logs, `capture`,
`load-full`, `short`, `m2-final`, `segments`, `isolate-final`, `stack`,
`native`, `regression`, `bmnet-test`, `bmload-test`, `m1-final`,
`swarm.d`, `source.sha256`, `efi.sha256` and `evidence.sha256`.
The earlier `matrix-*` and `m2` failures are separate. The final source
manifest matched all 23 changed baremetal code/test files. The CLI
collected all test processes. No logged QEMU or process in the staged
working trees remained. The private temporary QMP sockets, FATs, config
and VARS were removed. The staged source, build and screenshot copies
were removed after transfer. No PNG is part of the commits. No push or PR.
