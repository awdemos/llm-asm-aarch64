# Bare-metal swarm M4 | NO-GO on GPU 3, cycle 1

15 December 2026 (MSK). Local branch `alesha-pro/baremetal-swarm`,
base `209adc2`, initial hardware profile `f35aae987ba455734f1f899427e728809d1dc45e`.
No push or PR. The input SWARM_RFC.md remains untracked.

## Current result | BAR matching, 04:35-04:36 MSK

**M4.1 NO-GO, GPU 3 cycle 1, 0/3 qualified.** The loader and QMP now
agree on all three GA102 memory BARs. FWSEC, GSP initialization,
M2 compute and DMA, and engine initialization succeeded. The guest
then printed `SW NO-GO` before the smoke response and network READY.
It drained and powered off through S5. The stop gate ended hardware
testing immediately. Only GPU 3 required recovery, which passed.

### BAR fix and preflight

Commit `5b0c49e550c67e570329b9e88ff6bd607b2e4766` changes only
the SWARM_HW build. In discovery.inc the ECAM scan marks memory BAR
starts, excluding I/O and upper halves of 64-bit BARs. For the PCI I/O
handle at that segment and BDF, the loader queries all six
GetBarAttributes indices. Each valid memory descriptor with nonzero
base and length must match exactly one ECAM base. The loader stores its
length at the matched register slot. Unknown and ambiguous bases and
duplicate descriptors fail. No BAR sizing writes are needed.
The platform check requires 32-bit non-prefetchable BAR0 and 64-bit
prefetchable BAR1 and BAR3. The size, alignment, GOP separation and
bridge checks remain in force.

* A native assembly test of the match loop passed with shuffled 64-bit
  bases, duplicate descriptors, I/O, upper halves, unknown and
  ambiguous bases. This test used synthetic records.
* Ordinary EFI, Qwen35 EFI, bmnet and bmload matched the four
  SWARM_M0_M1_REPORT.md hashes byte for byte. SWARM_SIM.EFI also
  matched its previous digest. Both test-swarm and test-swarm-hw
  passed, as did verify, Tiny C, HTTP security, test-net, test-bmload
  and fuzz-replay. The long CPU_SIM campaigns were not repeated.
  Host tests passed for delayed QMP, early serial and stderr capture,
  asynchronous reset detection and isolated rollback errors.
* Original ISO, GSP, GGUF and PLE hashes matched the inputs below.
  Read-back verified the ESP files and both complete shard extents.
  The 1.5x memory requirement was 48,054,811,056 bytes for the
  20,516,282,464-byte GGUF and 11,520,258,240-byte PLE. Each VM had
  64 GiB. Original inputs were unchanged.

| Artifact | SHA-256 |
|---|---|
| SWARM_QWEN35.EFI | `050bd18394043d5e11a820b9dae0942365930c5c60c5231e22e97e7c5bade347` |
| Full RO ISO, 32,145,604,608 bytes | `0402259b493634d047da5f4ff7d421fb62f9a2593e30684664a7d5f049211d66` |
| RO optical prefix, 104 MiB | `f7337170c5382d1bb29c14e82e9dae51b524165d062d895d7f15584883e37c55` |

### Full-media tests before VFIO

Both no-GPU boots read both shards, printed `WDT OK` and
`SW CFG GOP S5 OK`, then halted at the expected zero-GA102
`M0 ERROR 0000000000000000`. Each exited 0 on host-qmp-quit with
zero resets. The times below are single COM1 observations with the
host page cache left intact. The NVMe run recovered the previously
missing 32 MiB BAR2 length.

| Device | GGUF + PLE, s | Memory BARs matched to QMP (base / bytes) |
|---|---:|---|
| Emulated NVMe | 20.969904 | BAR0 0xc1000000 / 0x4000, BAR2 0x2000000000 / 0x2000000 |
| virtio-blk-pci | 9.547531 | BAR1 0xc1231000 / 0x1000, BAR4 0x2000000000 / 0x4000 |

### Physical cycle and stop

Only host c5:00.0/.1, group 18, was assigned to node 3. QEMU PID
626570 used virtio-blk-pci, a 128 GiB q35 hole, X-PciMmio64Mb=131072,
std VGA, e1000 with a socketpair, and private VARS, fw_cfg and QMP.
QMP startup took 8.240 s. Guest 01:00.0 was 10de:2204.

| Resource | ECAM base | Loader and QMP length |
|---|---|---:|
| BAR0 | 0xc1000000 | 16 MiB |
| BAR1 | 0x2000000000 | 32 GiB |
| BAR3 | 0x2800000000 | 32 MiB |

| Seconds from Popen | Guest observation |
|---:|---|
| 14.056787 | WDT OK |
| 15.337886-21.442218 | Full GGUF and PLE loaded in 6.104332 s |
| 21.966386-21.968522 | SW CFG GOP S5 OK, SW BAR0/1/3 16M/32G/32M GOP separate, ExitBootServices |
| 22.262295 | VBIOS FWSEC PARSED OK |
| 24.068484 | GSP_INIT_DONE, result 0 |
| 24.107935 | M2 PASS, 256/256 SM86 threads and GDDR6X DMA, endpoints 0x1000 and 0x12fd |
| 27.185967 | First byte of ENGINE READY after weight upload and packing |
| 27.597387 | SW NO-GO and SW DRAIN in one COM1 read |
| 27.831666 | SW FENCES FREE UNLOAD HALTED BME_OFF after GSP event 0x100c with result 0 |
| 27.832138 | ACPI S5 shutdown |

The guest initiated the failure drain itself. No operator COM1 q
was sent. QMP recorded guest-shutdown with guest=true, zero RESET
events and no host quit. QEMU exited 0 after 28.955 s. The launcher
exited 1 because qualification failed. No SW SMOKE, SW READY, status
or beacon was observed. The unload marker is guest evidence.

**Cause unresolved.** The last byte of the ENGINE READY line preceded
SW NO-GO by 410.478 ms. In qwen35/bm_qwen35_main.asm:257-330 the
engine announces initialization before network setup and entry into
the swarm loop. The 300 ms static address check in swarm/config.inc
could explain part of this interval. Its completion is unconfirmed.
The pre-smoke checks in swarm/hardware.inc:201-407 share sw_bad_run
at line 481. They cover network readiness, owner slot setup, prompt
and context bounds, early EOS, output length, decode timing, BAR0
temperature, VRAM accounting and sample validation. The smoke marker
requires 16 decode steps and nonempty aggregate output. The logs
identify neither the failing check nor the number of completed steps.
A diagnostic build should record a distinct stage and reason for each
failure, network state, node ID, token count and, only if sampled, raw
sensor and VRAM values. Keep every existing rejection threshold.

### Recovery and scope

All VFIO descriptors closed. Group access and overrides were removed,
nvidia and snd_hda_intel rebound, persistence returned enabled and
c5:00.0 retained flr. CUDA vectorAdd passed on GPU 3 by UUID
`GPU-f3f23280-5984-c476-1839-3c58cc305a02` with 50,000 elements.
The card returned to 1 MiB. Preflight, recovery and delayed recheck
JSON were identical, including all four BDF/UUID pairs, PCI resources,
open clients, services and 12 AER files. No new Xid, AER or IOMMU
fault appeared. The audio detach warning recurred and HDMI inputs
registered again. No global reset or host network change was made.
The run's QEMU processes, sockets, scratch media and staged copy
were removed.

GPU 0 was excluded. GPU 2 and GPU 1 had zero assignments.
ruach-studio (PID 2498) and comfyui (PID 2481) stayed active/running
throughout. Both 3003/health and 8188/queue returned HTTP 200 before
and after recovery and at recheck. Cycles 2 and 3, M4.2 and M4.3
were blocked. There are no verified Qwen4 output tokens, live
temperatures, tok/s, A4 timings, paired benchmarks, case scores,
three-node repairs, screenshots or video from this run.

The Mac copy passed all 79 SHA-256 checks. Replaying timing.py,
markers.py and barcheck.py reproduced timeline.log, markers.log
and bar-gpu3-1.log exactly. The archive includes COM1 byte timing,
QMP, PCI, rollback, kernel and health records. Its manifest SHA-256
is `25f7c2ff784bcccd407cf65578dd13c082b8d7fd66ee96c131ec930221b96c50`.

* Rig: `/mnt/nvme/projects/baremetal-swarm-ci/runs/20261215T013214Z-04c9cf66/`
* Mac: `/Users/superalesha/dev/projects/agents/no-projects/frontier-ai-systems-2026-12/round4_2026-12-14/swarm_m4_hardware/20261215T013214Z-04c9cf66/`

## Previous retry | watchdog and virtio, 04:25-04:26 MSK

**M4.1 NO-GO.** GPU 3 passed host recovery but is **0/3 qualified**.
The guest read both full shards, found one GA102 and printed
`SW CFG GOP S5 OK`. Its BAR3 length was missing. The platform check
stopped the guest before GPU MMIO, FWSEC, GSP initialization and M2.
Neither a Qwen4 smoke response nor network READY was reached. There
was no guest reset. No further physical run followed this failure.

### Loader, media and host checks

* Commit `2cf1159cd4e1b30d4aec45edead7c60a18aecf11` calls
  SetWatchdogTimer(0, 0, 0, NULL) before loading the payloads under
  SWARM_HW only. The existing efi_call adapter aligns RSP to 16 bytes,
  reserves 48 bytes including the 32-byte shadow space and maps the
  arguments to RCX, RDX, R8 and R9. Nonzero status prints WDT ERR and
  stops. WDT OK was observed in both no-GPU and physical runs.
  The external 900 s deadline remains active. The faster disk and
  watchdog changes were introduced together, so the earlier 300 s
  reset remains consistent with a watchdog timeout but is unproven.
* Fresh checks of the original ISO, GSP and both shards matched the
  source digests below. Both ESP files and both extents were read back
  and verified. GGUF + PLE requires 48,054,811,056 bytes with the 1.5x
  margin. The VM had 68,719,476,736 bytes. The new 32,145,604,608-byte
  raw ISO and its 104 MiB optical prefix were read-only. The prefix
  ends before ASMLGGUF, so the guest must read the payload from the
  second device. No original input was modified.
* Ordinary EFI, Qwen35 EFI, bmnet and bmload matched the four reference
  hashes in SWARM_M0_M1_REPORT.md. The SWARM_CI image matched the
  original regression hash below. Offline verify, Tiny C, HTTP security,
  test-net, test-bmload, fuzz-replay, test-swarm and test-swarm-hw
  exited 0. The earlier long CPU_SIM campaigns were not repeated.
  The first stock build wrapper stopped because input hashing was
  still in progress. The final gate verified all inputs before VFIO.

| Retry artifact | SHA-256 |
|---|---|
| SWARM_QWEN35.EFI | `51b4b234633b79fac69cd5b130fe580bc161b9ce64b5a1956a0526f93ec3f126` |
| Full RO ISO | `ceab5181a38a5732bcd48253430aee0c413d6dc01671857be4d9571108c38962` |
| RO optical prefix | `3bd6221c59bf1c31dabce0a5e9245898c76f1bce56bf78b0641e37ea7c64001b` |

### Full-size reads and QMP monitoring

The external launcher starts independent serial and stderr readers
at Popen. A third thread continuously records QMP messages with
monotonic timestamps from the greeting onward. Only replies go to
the command queue. A test delivered an unsolicited guest-reset with
the process still alive, interleaving a RESUME event with a command
reply. The event woke the monitor. The delayed handshake, two
200,000-byte streams and isolated rollback EINVAL tests also passed.

The first no-GPU virtio run reached the expected halt, then the reader
reported ECONNRESET after QEMU logged host-qmp-quit. The launcher now
accepts that socket close only after SHUTDOWN and checks the event
reason and process exit separately. The complete no-GPU test was
rerun successfully before assigning c5. The NVMe comparison used the
same EFI and media in a separate no-VFIO VM after the physical stop.

| Run | GGUF s | PLE s | Combined s | Time to SW CFG GOP S5 OK from launch, s |
|---|---:|---:|---:|---:|
| No GPU, virtio-blk-pci | 6.089 | 3.559 | 9.649 | 14.521 |
| GPU 3, virtio-blk-pci | 3.971 | 2.498 | 6.469 | 21.716 |
| No GPU, emulated NVMe | 15.291 | 8.794 | 24.086 | 29.148 |

Each measured run read all 19,565 MiB of GGUF and 10,986 MiB of PLE
as displayed by the loader. Times come from serial byte offsets at
the start and completion markers. The host page cache was not flushed.
These single observations measure guest loading, not sustained device
bandwidth. Both no-GPU runs saw zero GA102s, reached the expected
`M0 ERROR 0000000000000000` halt and exited 0 on QMP quit. All three
runs recorded only host-qmp-quit as their shutdown reason.

### Why the physical cycle stopped

Before the physical boot a handle check found a transient client after
the audio function had moved to VFIO. The launcher rolled back audio,
overrides and persistence. The GPU function never left nvidia in that
transaction and no VM started. The observed PID had exited before
identification. Subsequent samples saw short-lived nvidia-smi clients.
The revised check waits for such queries to exit and still requires
zero open GPU and DRM handles before detaching. The CUDA check,
all original settings and service health passed before proceeding.

The sole physical VM was PID 592725. QMP was ready in 8.217 s.
The previous q35, OVMF, 128 GiB aperture, std VGA, e1000 socketpair,
private fw_cfg and separate root port were retained. Both NVIDIA
functions were present. The virtio BAR4 started at 0x2802000000,
outside the root port window ending at 0x2801ffffff.
At 21.716 s serial reported `M0 ERROR 0000000000000100`.

| GA102 resource | ECAM base | QMP length | Loader length |
|---|---|---:|---:|
| BAR0 | 0xc1000000 | 16 MiB | 16 MiB |
| BAR1 | 0x2000000000 | 32 GiB | 32 GiB |
| BAR3 | 0x2800000000 | 32 MiB | 0 |

`discovery.inc:334-375` omits size only for an empty length entry.
The missing BAR3 size therefore fails the 32 MiB check at
`swarm/hardware.inc:47-48`. The value 0x100 printed by fail is the
packed guest BDF still in RAX. It is not a GPU error code. QMP quit
was recorded at 21.743 s. QEMU exited 0 without a signal and the
launcher exited 1. There was no COM1 drain, GSP unload or S5.

**Independent no-GPU diagnosis.** The emulated NVMe controller
1b36:0010 on the same root port had two 64-bit memory BARs including
a 32 MiB controller memory buffer. Its second length was also missing
with the unchanged loader. In a separate diagnostic-only EFI, tracing
all six GetBarAttributes indices for that NVMe device gave the following.

| EFI index | Config slot base | Returned base | Returned length or status |
|---:|---|---|---|
| 0 | 0xc1000000 | 0xc1000000 | 0x4000 |
| 1 | 0 (upper half) | 0x2000000000 | 0x02000000 |
| 2 | 0x2000000000 | none | EFI_UNSUPPORTED |
| 3-5 | 0 | none | EFI_UNSUPPORTED |

This OVMF build enumerated that device's resources consecutively.
`discovery.inc:434-463` skips empty config slots and expects the
firmware index to equal the register slot. This explains the NVMe
failure and is a likely cause of the GA102 result. The actual GPU's
individual descriptor replies were not traced. A follow-up should
query all six indices, match valid memory descriptors to unique ECAM
bases on the same BDF, and reject missing, conflicting or ambiguous
matches. Keep the existing size, alignment, type and bridge checks.
No BAR sizing writes or fallback lengths were used.

### Host recovery and remaining gates

The launcher confirmed PCI COMMAND 0003 and no open group fd before
rebind. Both overrides were cleared, the group ACL was removed and
the original nvidia and snd_hda_intel bindings and persistence were
restored without errors. The c5 method remained flr throughout. No
explicit reset was issued and the kernel's internal reset was not
traced. CUDA vectorAdd passed on GPU 3 by UUID with 50,000 elements.
GPU 3 returned to 1 MiB. The preflight and final JSON snapshots match,
including all four UUIDs, both PCI resource lists, 12 AER files and
open clients. No new Xid, AER or IOMMU fault appeared. The audio
detach warning recurred and HDMI inputs registered on return.

GPU 0 was excluded. GPU 2 and GPU 1 each had zero assignments. No
service stop or restart was needed. ruach-studio (PID 2498) and
comfyui (PID 2481) stayed active/running. Both HTTP probes returned
200 before and after the run on 3003/health and 8188/queue.
Only c5 required M4.4 recovery. Cycles 2 and 3, M4.2 and M4.3 were
skipped. There is no 128-ID comparison, throughput ratio, A4 sample,
20-case score, live BAR0 temperature, tok/s, repair run, PNG or MP4.

Rig archive `/mnt/nvme/projects/baremetal-swarm-ci/runs/20261215T011946Z-950eca95/`.
Mac copy `/Users/superalesha/dev/projects/agents/no-projects/frontier-ai-systems-2026-12/round4_2026-12-14/swarm_m4_hardware/20261215T011946Z-950eca95/`.
All 95 entries verified on both hosts. SHA256SUMS digest
`a617307a161d16cada30ff2b38811f6ebc81c20e6d83aa54c3c0724bd0c024ad`.
See timeline.log, gpu3-1.serial, gpu3-1.pci, gpu3-1.qmp,
gpu3-1.journal, diag-nvme.serial, health-final.log and cleanup.log.
The exact external host tooling is archived with the logs. Task
processes, scratch media, private configuration, sockets, staged
sources and lock were removed. No host network changes or pushes.

## Previous retry | guest reset during PLE, 04:05-04:15 MSK

This earlier run used hardware profile `f35aae9`, before the watchdog
and disk changes. **M4.1 stopped on a guest reset during the PLE read.** The longer QMP
handshake succeeded. The first GPU 3 cycle failed before FWSEC, GSP startup,
M2, a Qwen4 answer, network READY or guest shutdown. The host recovered
the card and its audio function. This leaves GPU 3 at **0/3 qualified**
for the retry. Cycles 2 and 3 were skipped. GPU 2 and GPU 1 each have
zero attempts. GPU 0 remained excluded.

### Changes tested before assigning the GPU

The host launcher lives in the rig run directory. The retry used the
same EFI as the first attempt. Two threads start directly after Popen,
before QMP negotiation, and drain serial and stderr into separate byte
streams with monotonic offset and length records. The QMP socket timeout
is 150 s within the 900 s boot budget. A delayed QMP test replied after
7.061 s and verified all 200,000 bytes on each pipe. A separate no-GPU
test using shard headers reached the expected missing-device failure
after SW CFG GOP S5 OK. Neither test counts toward qualification.

Rollback isolates ACL, unbind, override, rebind and persistence steps
and records individual errors. The c5 function already had `flr` and
received no reset_method write. For a different original method the
helper selects FLR before assignment and tries `default` last, after
both rebinds and persistence. A simulated EINVAL at that step left the
preceding recovery actions intact. This run's physical allowlist was
c5 only. The other cards' reset behavior remains untested.

The four source SHA-256 values, both optical extents, ESP firmware and
EFI matched the media table below. The rebuilt read-only ISO was
32,145,604,608 bytes, SHA-256
`b25c64013c501c8c88eece71e153efe09843e03e5e2b398db35f1f6969797a18`.
The nonempty PLE and the RAM margin were checked again. QEMU 6.2.0
and OVMF 2022.02-3ubuntu0.22.04.7 used the same 64 GiB guest, q35
aperture, separate VGA, isolated e1000 socketpair and private VARS
and fw_cfg as the original run. No host network changes.

### Cycle 1 evidence

| Elapsed seconds | Observation |
|---:|---|
| 0.000 | QEMU PID 465327, host monotonic 7302.273 s |
| 0.054 | QMP greeting |
| 8.324 | qmp_capabilities succeeded, total startup time to reply |
| 13.863 | BdsDxe started Boot0001 from the read-only DVD |
| 13.864 | M0 EFI, image base 0x180000000 |
| 15.001 | GSP.DAT file CRC32 0x0def2d78 verified |
| 15.004 | BlockIO began the 19,565 MiB GGUF |
| 224.559 | GGUF v3 loaded, started 10,986 MiB PLE |
| 311.268 | Last COM1 byte, 32nd PLE progress dot |
| ~313.867 | QMP SHUTDOWN, guest=true, reason=guest-reset |
| 601.440 | QEMU reaped after forced termination, exit -9, no beacon |

QMP `info pci` showed 10de:2204 at guest 01:00.0 with BAR0 at
0xc1000000 and the 32 GiB BAR1 at 0x2000000000 through 0x27ffffffff.
The bridge window extended through 0x2801ffffff, covering BAR3.
10de:1aef was at 01:00.1. The host reported VmLck 67,125,072 kB
and VmPin 0 kB. These observations establish the QEMU mapping only.
The guest driver never reported BAR validation or MMIO telemetry.

Serial recorded 647 bytes in 591 contiguous chunks and stderr was empty.
The QMP event carries UTC 01:10:50.932496. Converting it to host
monotonic time using a post-run clock sample gives about 300.004 s
after BdsDxe start and 300.002 s after M0 EFI. This is consistent with
the five-minute UEFI boot watchdog. The event does not identify the
reset source. In `loader.asm:52-110` the hardware path calls
`load_qwen35_payloads` before ExitBootServices with no watchdog
extension. In `drivers/nvidia_ga10x/ga10x_qwen35.inc:145-235` the
2 MiB BlockIO loop prints one dot per 256 MiB, so at least 8,192 MiB
of PLE had been read. No completion marker followed. A bounded
SetWatchdogTimer call before the long reads and a full-size no-GPU
loader test would help test this hypothesis. No EFI change or further
boot was made after the stop.

### Abnormal exit and host recovery

The launcher polled the process and serial after PCI inspection. It
did not continuously read unsolicited QMP events. The SHUTDOWN event
was recovered manually from the task's QMP connection while the
process remained alive with no more guest output. QMP quit and SIGTERM
did not release it. After verifying the PID, parent, working directory
and unique ISO, only this QEMU was sent SIGKILL at 01:15:37 UTC. The
launcher exited 1 on its missing drain / beacon assertion after rollback.
No COM1 q, clean GSP unload or ACPI S5 occurred. Continuous QMP event
monitoring was added for the subsequent watchdog and virtio retry.

* Before rebind the launcher confirmed PCI COMMAND 0003 (bus mastering
  off), no logged VFIO reset or DMA failure and no open group fd.
  It removed the temporary ACL, released both VFIO functions, cleared
  both overrides, rebound nvidia and snd_hda_intel and restored
  persistence. The recovery error list was empty. No explicit bus reset
  was issued. The kernel's internal reset operation was not traced.
* Both PCI snapshots, all four BDF/UUID pairs listed below and all 12
  AER counter files matched. No new Xid, AER, PCIe bus error or IOMMU
  fault appeared. The c5 device passed CUDA vectorAdd on 50,000
  elements by UUID, then returned to 1 MiB. A transient nvidia-smi
  process in final.json exited and the subsequent handle check matched
  the original persistence daemon alone. The audio driver registered
  the HDMI inputs again after its detach warning.
* ruach-studio (PID 2498) and comfyui (PID 2481) stayed active/running
  without a stop or restart. HTTP 3003/health returned 200 with status
  ok. HTTP 8188/queue returned 200 with both queue fields.
* The recovery part of M4.4 covered only c5. M4.2 and M4.3 stayed
  closed. No greedy comparison, paired performance runs, A4 samples,
  diagnostic cases, repair trials, live telemetry or three-screen media
  were produced. The regression results below belong to the original
  build. The retry changed only the external host tooling.

### Retry archive

Rig run `/mnt/nvme/projects/baremetal-swarm-ci/runs/20261215T010221Z-907259bb/`.
Mac copy `/Users/superalesha/dev/projects/agents/no-projects/frontier-ai-systems-2026-12/round4_2026-12-14/swarm_m4_hardware/20261215T010221Z-907259bb/`.
All 38 entries of SHA256SUMS verified on both hosts. The manifest
SHA-256 is `1b18f0763b921f249eda652fdd64785904b73ef616e57a37765a3bfecb06b2e7`.
The archive contains the launcher and its tests, input and media hashes,
raw serial and clocks, PCI tree, QMP event and stop records, timeline,
transaction journal, kernel window, snapshots, CUDA and HTTP results.
The temporary images, shard headers, staged source, private tmpfs
directory, sockets, group device and lock are gone. Do not replay the
archived scripts.

## Original attempt | 6 s QMP timeout

**Do not count a hardware run.** The first attempt reached VFIO and the
QMP greeting. The launcher timed out waiting for the capabilities reply.
It quit QEMU before it started collecting the serial stream. No guest
smoke, network READY, clean guest unload or S5 was established. The first
failed cycle ends hardware qualification under the agreed stop rule.

### Original host recovery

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

### Original attempt timeline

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
but does not identify a GPU or firmware fault. The original serial pipe
was not drained concurrently. The retry above addressed the host issues.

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
  numerical parity, GPU latency, guest driver BAR checks, GSP operation,
  successful model response, actual controller shutdown or hardware HUD
  was verified. The full-model token capture and benchmark harness,
  20-case evaluation and continuous three-screen recorder were not run
  or qualified. No performance or reliability claim follows.

## Original media integrity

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

## Original regression results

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

## Original evidence and cleanup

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
