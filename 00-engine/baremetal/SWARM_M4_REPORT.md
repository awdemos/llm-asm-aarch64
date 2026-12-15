# Bare-metal swarm M4 | NO-GO on GPU 3, cycle 1

15 December 2026 (MSK). Local branch `alesha-pro/baremetal-swarm`,
base `209adc2`, hardware profile `f35aae987ba455734f1f899427e728809d1dc45e`.
No push or PR. The input SWARM_RFC.md remains untracked.

**Do not count a hardware run.** The first attempt reached VFIO and the
QMP greeting. The launcher timed out waiting for the capabilities reply.
It quit QEMU before it started collecting the serial stream. No guest
smoke, network READY, clean guest unload or S5 was established. The first
failed cycle ends hardware qualification under the agreed stop rule.

## Host recovery

The original four NVIDIA UUIDs were visible again, including GPU 3 at
0000:c5:00.0. Both functions regained their original drivers, both
overrides are empty, all six saved resource entries per function match.
Persistence is enabled and the device returned to 1 MiB after a successful
50,000-element CUDA vectorAdd (device selected by UUID). No new Xid, PCIe
bus error, AER event or IOMMU fault was observed. All exposed AER counters
on both functions and the upstream port matched the preflight snapshot.

**One host setting differs.** The initial reset method list was `flr bus`.
The launcher limited .0 to `flr`. Restoring the original string after
VFIO release returned EINVAL with kernel message `Unsupported reset method
'bus'`. This interrupted automated rollback. After verifying QEMU exit,
absence of group FDs, PCI identity and disabled bus mastering (COMMAND
0003), recovery cleared the overrides, bound nvidia and snd_hda_intel,
and restored persistence. Writing `default` to reset_method after rebind
left **flr only**. No further hardware attempt, device removal, rescan,
explicit bus reset, module unload or host reboot. The presence of .1
during kernel method discovery is a possible explanation, unproven.
No independent trace establishes the exact reset taken internally by
VFIO. A clean FLR cycle cannot be claimed.

| Host index | BDF (.0/.1) | UUID after recovery | Qualified | Result |
|---|---|---|---|---|
| 0 | 01:00 | GPU-87547215-f876-fd2b-9970-f899e1cb5dd5 | excluded | untouched |
| 1 | 41:00 | GPU-88c36ce2-6837-ea9e-d89a-d58def400bba | 0/3 | no attempt |
| 2 | 81:00 | GPU-380969c1-e71b-2045-c193-fd5a8e398a19 | 0/3 | no attempt |
| 3 | c5:00 | GPU-f3f23280-5984-c476-1839-3c58cc305a02 | 0/3 | first attempt failed, 2 and 3 skipped |

NVIDIA minor numbers were 3/2/1/0 in that order. The kernel reported
an NVLink shutdown message labeled GPU0 during the c5 unbind. The c5
device is minor 0. No binding action targeted 01:00. The sound driver
reported a probe warning during detach and registered the HDMI inputs
again on return. The c5 audio symlink points to controlC0. Audio playback
was not tested. No commands stopped, started or restarted services.
ruach-studio.service (PID 2498) and comfyui.service (PID 2481) remained
active/running. Local GETs returned 200 on 3003/health (ok) and 8188/queue.
No compute job was submitted to any of the three untouched cards.

## Attempt timeline

Linux 5.15.0-185-generic, NVIDIA 610.43.02. Group 18 contained only the
pair on 0000:c0:03.1, secondary and subordinate bus c5. Audio lacked a
per-function reset file. The host had interrupt remapping, unsafe interrupts
and unsafe no-IOMMU mode disabled, and no active NVLink reported on c5.
Exclusive task lock and checks for open DRM, audio and GPU clients preceded
capture. Only c5 persistence was temporarily disabled. Temporary BDF
overrides and a group-specific ACL gave the unprivileged guest process
access to /dev/vfio/18. VFIO_GROUP_GET_STATUS returned 1 (viable).
No global ID matching, host bridge, TAP, routing or firewall changes.

QEMU used pc-q35-jammy/KVM, CPU host with host-phys-bits, 1 vCPU,
64 GiB, process memlock limit 80 GiB, 128G PCI hole, OVMF X-PciMmio64Mb
131072, VGA at 02.0, e1000 at 03.0 with no option ROM, one socketpair
without uplink, a dedicated root port at 04.0 with both functions,
secondary GPU ROM BAR off, private VARS and fw_cfg on tmpfs, RO pflash
CODE and RO raw CD-ROM. No actual pin count or guest PCI tree was collected.

| Host monotonic s | Observation |
|---|---|
| 6806.063 | Started QEMU PID 449418 |
| 6812.171 | 6 s socket deadline on qmp_capabilities, abnormal QMP quit requested |
| 6813.493 | Kernel VFIO capability messages during startup |
| 6815.193 | QEMU reaped, exit 0, no guest S5 evidence |
| 6815.440 | After ACL removal and VFIO detach, reset method restore failed |
| 6836.238 | Rebound, kernel default reported flr, subsequent CUDA check passed |

The host launcher exited 1. Its short control socket deadline fired well
before the 900 s boot limit. The timing is compatible with slow VM startup
but does not identify a GPU or firmware fault. The serial pipe was not
drained concurrently. For a separately authorized qualification, collect
serial and stderr from process creation, allow QMP startup within the boot
budget, and isolate rollback steps so a rejected reset setting cannot
skip driver restoration. Resolve the reset method discrepancy first.
Do not replay the run scripts.

## M4.0 implementation and limits

The separate `make SWARM=1 qwen35-efi EFI_RELOC_FLAGS=` target emits
build/SWARM_QWEN35.EFI and a distinct qwen35/build/swarm payload.
Use the external NVIDIA tree and model paths documented in M0/M1 on
this NASM 2.15 host. The final medium retained the verified GGUF and
PLE extents from the first pack and used a freshly packed optical prefix
with the final EFI. The original reference ISO, firmware and weights
were read only. The new project sources are MIT. NVIDIA inputs, GGUF,
QEMU and OVMF remain external. No release licensing audit.

* Firmware checks the configuration, GOP, S5, BAR descriptors, root port
  windows and GPA width before reaching GPU MMIO. The engine checks Qwen4,
  PLE and 40 layers / 256 experts. The transport uses the existing SWM1
  state machines and scheduler. The poll callback preserves integer,
  flags and x87/SSE/AVX state and leaves the M2 deadline in place.
* The dedicated HAL loop builds ChatML without tools. The doctor receives
  a signed diagnostic report and generates greedily. The parser strips
  outer whitespace and accepts only a bounded candidate alphabet. The
  owner performs Tiny C validation and the two bank passes. A new decode
  sample and signed observations drive the owner and witness checks.
  The CI generator is excluded from the hardware image.
* Status and GOP consume the BAR0 die reading, wait-loop PGRAPH fraction
  (instantaneous fallback), VRAM allocator use, packed guest BDF, sample
  age and per-step TSC speed. COM1 q requests a local drain between HAL
  calls, semaphore check, group disable, RM_FREE, unload RPC, mailbox
  and RISC-V halt checks, bus mastering off and S5.
* All of the above is source/build evidence. No live calibration,
  numerical parity, GPU latency, actual BAR placement, GSP operation,
  successful model response, actual controller shutdown or hardware HUD
  was verified. The full-model token capture and benchmark harness,
  20-case evaluation and continuous three-screen recorder were not run
  or qualified. No performance or reliability claim follows.

## Media integrity

| Artifact | SHA-256 |
|---|---|
| Reference baremetal-qwen4-35b.iso | `8aa4c43a5449f96857fc52098f2ef40321b0e963163467298675b0d4c4382b88` |
| UD-IQ4_XS shard 1 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| PLE shard 2 (symlink to UD-Q4_K_M shard 2) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| GSP.DAT | `00da3fd9b41db8afd661c9dcec2a32a31d3c14b93e6d7112d4fb3f46876525ce` |
| Final SWARM EFI | `48eca9c4d7885fde7f793b068a6c3b32082bf72ec65aec27e03162b7d9ca4863` |
| Final RO ISO | `e25c1add3a9b25b3c2f4a599e52d53ae8ec6b1d67b725adfe83db4c13917bfaf` |

Read back both ESP files and both aligned extents from the final
32,145,604,608-byte ISO. GGUF 20,516,282,464 bytes at 109,056,000,
PLE 11,520,258,240 bytes at 20,625,342,464. Required 48,054,811,056
bytes fits 68,719,476,736. A no-GPU loader test on the earlier EFI
read both full shards. A separate negative test used only two real
shard headers with the final EFI. It reached SW CFG GOP S5 OK and
stopped at zero GPUs as intended. Neither is a hardware attempt.
The first ESP inspection read the xorriso header row as an LBA. Parsing
the data row fixed this and final media verification exited 0.

## Unreached gates

128 greedy IDs, five paired long-prompt benchmarks, 95% median threshold,
A4 drain gaps under real inference, BAR0 temperatures and real tok/s are
unmeasured. No diagnostic reports were evaluated (no X/20 score or false
HEALED count). No simultaneous GPU runs, no live repairs, no verified
three-screen recording and no hardware PNG or MP4. The services never
entered the shutdown stage. M4.4 recovery covered only the attempted pair.

## Regression results

* Rebuilt ordinary EFI, Qwen35 EFI without SWARM, bmnet and bmload.
  All four SHA-256 values matched the M0/M1 report both before and
  after hardware work. The NASM 2.15 compatibility switches were the
  same as M0/M1. Offline verify, test-net, 13 Tiny C tests, 12 HTTP
  security tests, test-swarm, 3 bmload tests and fuzz-replay exited 0.
  The fuzz guard-page self-test intentionally faults. Both separate
  stock QEMU integration targets exited 0, including the bad-hash case.
* Native test-swarm-hw passed response extraction, status roundtrip,
  dynamic fault input 1374 and rejection of a mismatched reference,
  then HTTP and TCP checks. These use host-side test data only. Initial
  test setup missed the witness journal entry and owner baseline vectors.
  The corrected harness accounts for both before running the checks.
* CPU_SIM CI EFI SHA-256
  `c9045b1a96d4fa7170fa2cd027a94b8f26e04dadb79b553910263e5f3062753c`
  matched the previous image. M1 KVM 600.001 s delivered 360000/360000
  frames with zero RXO, p99 2 ms each, maxima 5/5/8 ms. Separate
  intentional overload lost 43262 of 50001, RXO 54, recovered at 604.
* M2 smoke used 3 rounds per direction. LIVE in 1.0288 s, 42 status
  transactions, p99 and max 88.931 ms. M3 passed 9/9 scenarios each
  with 2 and 3 guests. These were targeted reruns, not another full
  100-round and 180-boot campaign. Neither exercises physical devices.

## Evidence and cleanup

Rig run `/mnt/nvme/projects/baremetal-swarm-ci/runs/20261215T004008Z-4453426e/`.
Mac evidence `/Users/superalesha/dev/projects/agents/no-projects/frontier-ai-systems-2026-12/round4_2026-12-14/swarm_m4_hardware/20261215T004008Z-4453426e/`.
The 23 files in SHA256SUMS include gpu3-1.journal (monotonic events),
cycle1.log (both exceptions), kernel-window.log, precheck, recovery.log,
final.json, health.log and media and regression evidence. The run directory
also retains the exact launcher and recovery source for diagnosis.
No production key was copied. The test processes exited, group 18 and the
temporary ACL are gone, temporary sockets, private configs, VARS, lock,
staged source, scratch ISO and header fixtures were removed. No host
service was installed. No binary media in Git.
