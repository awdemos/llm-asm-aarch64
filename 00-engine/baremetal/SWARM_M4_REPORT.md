# Bare-metal swarm M4 | Live three-GPU UEFI capture passed

15 December 2026 (MSK). Local branch `alesha-pro/baremetal-swarm`,
base `209adc2`, initial hardware profile `f35aae987ba455734f1f899427e728809d1dc45e`.
No push or PR. The input SWARM_RFC.md remains untracked.

## Blind diagnosis reshoot | 15 December 2026

**PASS LIVE, exit 0, run `20261215T064459Z-ec303864`.** One passing
take in two attempts for this reshoot. This does not qualify the
original three-clean-run gate. Source base `7000b76`, prompt changes
`aa1b579` and `f6ceddd`. Build run `20261215T063705Z-6035bf56`.

Three UEFI guests on one Linux KVM host used physical RTX 3090s via
VFIO (Doctor 81, Witness 41, Owner c5). The Tiny C fault was staged.
The profile 4 prompt now asks for a diagnosis and constrains output
format without giving the explanation or formula. The report includes
the source, units, scale, rounding contract, three failing vectors,
two endpoint controls and a live sample. The model saw no pixels.

Qwen4-35B-A3B produced the following on its first attempt:

```text
The bug is that integer division happens before multiplication, so any value below 2500 becomes 0 when divided by 2500 first. The fix is to multiply by 100 before dividing by 2500 to preserve precision.

PATCH: x * 100 / 2500
```

Of 2,501 inputs, 2,475 failed before the patch. Bank B passed all
2,501 in both directions. One A to B swap, zero rollbacks. The first
Witness VERIFIED was 54% at 137.4 tok/s, gen 2, CRC32 0fb6e337.
The later host check saw 56%. Owner received both RAM sources, an
active Bank B pointer check, the question and actual swap, rollback and
test counts. The generated reply says "then verified it with 2501
passing tests." This reverses the test and publication order. The
firmware tests before publishing (swarm/slot_tps.inc, .reverse and
.publish), then peers verify the live sample. The film preserves the
original words.

The rejected take `20261215T064038Z-ac11e742` exceeded the 100 ms
poll limit (308/267/266 ms) and recorded one RX residual each at
Witness and Owner. Owner denied the repair and the display skipped
a non-ASCII dash. The second build added the three measured counts
and an ASCII punctuation constraint to Owner. No change to the
diagnosis, parser, network gates or timing rules between takes.

* Accepted take delivered 644/644, 602/602 and 661/661 network frames.
  No residual, overflow, bad or missing frames. Poll maxima 23/21/20 ms.
  Status p99 388.092 ms across 144 replies.
* HDA reload before assignment reset the journal count from 28 to 4.
  Each take added 3, ending at 10/32. Both windows restored the host.
  COM1 q, GSP unload, BME off, S5 and three exits 0. All four GPU UUIDs
  in nvidia, four HDMI functions in snd_hda_intel, CUDA vectorAdd 3/3,
  no new Xid/AER, 36 AER files unchanged. Both services returned HTTP 200.
* All four ordinary EFI hashes match the previous table below.
  Both weight extents and GSP were checked. The second read-only
  boot CD contains the new EFI. The shared weight ISO still contains
  the unused first boot prefix.
* All three 25 Hz GOP streams (1,088 frames each) and the three crops
  of the synchronized raw file matched the PPM RGB hashes. Maximum
  QMP request skew 31.90 ms. The 35.000 s, 1080p60 desktop edit
  preserves 1x on all 198 dialogue and 2,440 background tokens, theme
  changes and graph growth. Four token-free pauses were shortened.
  Eight stills inspected, audio levels checked numerically only.
  Mac output directory is `swarm_m4_cinema_v2/` beside the first film.

| Artifact | SHA-256 |
|---|---|
| Second EFI | `2480c9787346e8fd92263cfbe2aaf94fe57e073de194d8a79a42aa7737a73e23` |
| Second boot CD | `3743d314ad2789a404cb92612c735bd3b4e7e31150d8cd9ae4ba2b769ae3be0f` |
| Weight ISO | `3474c43220d8318bfe8499b446575fac20aacb77cd871f0eefd4d4c1cdc03f1b` |
| Desktop zoom v2 | `a7d03bab20a3ac7d82c818a1241956fba945f796b4bddfb8fb54c3a9dd320bc0` |

## Follow-up | Live GOP film, 15 December 2026

**PASS LIVE, exit 0, run `20261215T054116Z-d6a973e1`.** All three
screens in the film come from this continuous run. Two of three cinema
assignments passed. The original M4.3 requirement for three clean runs
remains open. This follow-up started from `9f278fb`. Firmware is in
`4886a64` and capture tools are in `ddbff0e`.

### What ran

One Linux host ran three isolated KVM/Q35 guests with OVMF and an
emulated standard VGA GOP per guest. Each guest ran llm.asm directly,
with a dedicated physical GA102 assigned through VFIO. "0% Linux" in
the film refers to the guests. Doctor used GPU 2 (81:00.0), Witness
GPU 1 (41:00.0) and Owner GPU 3 (c5:00.0). GPU 3 was idle at 1 MiB
before assignment. All used Qwen4-35B-A3B UD-IQ4_XS with PLE.

The [runbook](tests/live3term/README.md) describes the opt-in
`SWARM=1 NASMFLAGS=-DSWARM_CINEMA` build and SWC2 profile 4. The
firmware uses the native split WM, semantic 2x chat log, theme presets
and GPU HUD. The WM header retains the usual key labels. The stage
takes local control through COM1. Each local chat token goes to the
display as it is decoded. Sender tokens, signed SWM1 HTTP payloads
on the e1000 network and authenticated receiver records were checked
for the three broadcasts and the final dialogue. System messages,
roles, diagnostic results and routing labels come from firmware.

This is a staged fault with live inference. The faulty Tiny C slot
is present at boot. The scheduler launches the incident after roll call.
Prompts supply the roles, preceding messages and telemetry, including
the graph value. The model has no visual input. The diagnosis prompt
receives the faulty source and test examples. The last reply receives
the bank state. No generated line was replaced or slowed down. The
serial trace also includes separate smoke and background throughput
tokens. These workloads feed the meters and stay out of chat.
The compute meter shows the GPU wait fraction. It is a proxy for load.
The throughput chart takes one live slot result per refresh with fresh
decode and holds its last sample when idle.

### Timeline from the first captured frame

| Seconds | Observed event |
|---:|---|
| 3.502 / 3.588 | COM1 g, then Doctor starts the 28-token greeting |
| 7.376 / 7.671 | Witness responds in 28 tokens, then switches to Matrix |
| 11.180 | Owner responds in 33 tokens, reporting 165 tok/s with a flat chart |
| 15.299 | FAULT, 2,475 failures among 2,501 inputs for `x / 2500 * 100` |
| 18.502 | Signed SOS to Doctor with source and five vectors including endpoint controls |
| 21.877 / 22.632 | Doctor generates 78 tokens, including `PATCH: x * 100 / 2500` on attempt one |
| 27.096 / 27.108 | Signed patch sent, Owner changes to amber |
| 29.705 / 29.708 | Compile Bank B, pass 2,501/2,501 forward and reverse, atomically switch A to B |
| 29.716 | HEALED, sample 1,706, fresh bars begin filling the throughput chart |
| 29.750 | Witness verifies generation 2, CRC32 `0fb6e337` and 45% at 113.5 tok/s by signed status |
| 34.339 / 37.630 | Witness asks in 18 tokens, Owner replies in 22 tokens |
| 37.862 / 43.662 | Witness receives reply, followed by a 5.8 s live hold |

The take lasted 40.16 s from g through the hold. Both banks remained
in memory. The active CRC changed from `c88fa686` to `0fb6e337` without
reboot or rollback. The first verified bar was 45%. The peak rate on
the Owner was 165.4 tok/s.

| Theme | Full repaint in RAM, ms | Including GOP copy and sfence, ms |
|---|---:|---:|
| Matrix | 0.705 | 2.502 |
| Fault | 0.777 | 2.724 |
| Patching | 0.770 | 2.607 |
| Healed | 0.767 | 2.094 |

These are guest TSC intervals from `SW THEME`. The sub-2 ms result
applies to RAM only. The second column of timings includes the transfer
to the GOP framebuffer. Neither measurement includes display scanout.

### Validation and recovery

* All 1,866 delivered network frames matched receive counts
  (631/631, 590/590, 645/645). Zero residual, RXO, bad or missing
  frames. Maximum polling gaps were 22/26/25 ms. The 141 signed
  status responses took 382.600 ms at p99 and 471.664 ms maximum.
  Stack watermarking is simulator-only. The hardware stack field
  of 65536 does not measure usage.
* After draining traffic, COM1 q led to GSP unload, bus mastering
  off, S5 and three guest exits with status 0. VFIO groups were
  released. All four original UUIDs returned to nvidia and all four
  audio functions to snd_hda_intel, including 41:00.1. CUDA vectorAdd
  passed on 3/3 assigned cards. No new Xid or AER events. All 36
  endpoint and upstream AER counter files matched. ruach-studio.service
  and comfyui.service restarted, with HTTP 200 on 3003/health and
  8188/queue. The HDA registration count reached 28/32 since the
  previous module reload. No module reload during this shoot.
* Build run `20261215T052914Z-96b3196c` passed the stock build,
  regression and short CPU_SIM suites (exit 0). Coverage includes
  Tiny C, HTTP, verify, networking, bmload, fuzz replay, test-swarm,
  test-swarm-hw and KVM discovery, 4,800/4,800 stress frames in 8 s,
  two RPC rounds, repair and rollback. The four ordinary EFI hashes
  and the legacy SWARM image match the five entries in the terminal
  rehearsal table below. A forced cinema rebuild matched the captured
  image byte for byte. GSP and both weight shards were checked.
  The boot CD contained the new EFI. The read-only virtio weight
  payload retained its original unused boot extent.

| Artifact | SHA-256 |
|---|---|
| Cinema EFI | `3e710ffe89bb628a16cb1cd78dafa85953a05e64e5a9a99443c8c918a1157563` |
| Boot CD | `634c74ac1bf5833b658f335c521b265e563a85ec21006d606c6894f241032e15` |
| Weight ISO | `f7c11eb11e44c1bacf28182574800d6b72b1114cd76a6992b8803d7ce85bb52d` |
| Final film | `b30f81b706da9468b7bf7773aa26c56ee0e638e59cdd775257103179b77c421b` |

An early relative manifest path failed on re-exec before VFIO.
Run `20261215T053434Z-a83d5cee` completed the exchange but failed the
unchanged 100 ms polling gate (111 and 118 ms, exit 1). Moving full
repaint into RAM and starting a fresh incident page with the Owner
message avoided slow VGA reads during scrolling. Run
`20261215T053841Z-0c63dc17` passed with a 30 ms maximum gap (exit 0),
but the generated reply incorrectly claimed that B overwrote A.
The final run supplied the actual bank state in the reply prompt,
checked the expected CRC and extended the hold to cover both dialogue
and wide shot. All three assignments recovered cleanly. Later host-only
edits for manifest paths, free space, mode checks and worker pool
shutdown received a preflight check (`20261215T054634Z-a2666a78`,
exit 0). There was no fourth hardware assignment.

### Media and checks

Mac output lives under
`~/dev/projects/agents/no-projects/frontier-ai-systems-2026-12/round4_2026-12-14/swarm_m4_cinema/`.

* `node1_gop.mp4` through `node3_gop.mp4` contain 1,092 lossless RGB
  frames each at 1280x800, 25 Hz. Parallel QMP requests used a common
  monotonic grid. Request skew was 0.273 ms median, 27.728 ms at p99
  and 45.301 ms maximum. Maximum deadline-to-completion was 65.655 ms.
  `baremetal_swarm_3screen_sync_raw.mp4` is the unedited 3840x800
  side-by-side source. Decoded RGB hashes of each master and each
  corresponding crop matched the original screendumps.
* `baremetal_swarm_llm_asm_cinema_1080p60.mp4` runs 43.683 s
  (2,621 frames). Layout changes run at 60 Hz over the 25 Hz sources.
  All three screens share the same source frame index. In focus the
  active screen is pixel-for-pixel at 1280x800. The throughput inset
  is an enlarged crop of the same Owner frame. All editorial graphics
  sit outside the screens. The H.264 export uses CRF 16, yuv420p and
  faststart. The 48 kHz stereo AAC target is 192 kb/s with
  `swarm_movie_52s.mp3` at 0.28 gain and 1 s / 2.5 s fades.
* Full decode passed. PCM correlation to the intended mix was 0.99892,
  peak -13.4 dBFS, mean -28.6 dBFS. No gap of 300 ms or longer below
  -55 dBFS. Audio playback was unavailable for direct listening.
  All eight exported `qa_frames/frame_01.png` through `frame_08.png`
  and a 45-sample motion sheet were visually inspected. No clipped
  glyphs or overlapping panels. One period wraps to the start of the
  next line in Witness chat. The side views give context at reduced size.
* `transcript.txt` gives the dialogue and times. `transcript_raw.txt`
  and `events.jsonl` preserve serial records, token IDs, capture timing
  and recovery evidence. `proof/` holds checks and raw pixel digests.
  Run `shasum -a 256 -c SHA256SUMS` in the output directory.

## Follow-up | Three live terminals, 15 December 2026, 07:50 MSK

**One authorized hardware rehearsal passed, exit 0.** The original
M4 series below still lacks three clean runs. This follow-up used a new
hardware profile from `934390e` and one simultaneous assignment of the
three physical cards. No repeat of the nine individual qualifications.
The [capture runbook](tests/live3term/README.md) lists the exact SSH
commands, the control files and the host recovery conditions.

### Host and build

In preparation run `20261215T043546Z-eb9b40c9`, both services were
stopped after checking the idle queue, sockets and GPU clients. No
/dev/snd clients or references to snd_hda_intel remained. With specific
approval, reloading that module restored all four HDMI functions,
including 41:00.1. This also affected 01:00.1. No graphics function on
01 was reassigned. Both health endpoints returned HTTP 200. The 48
audio-window AER files matched. The launcher never reloads the module.

The regression passed Tiny C, HTTP, verify, networking, bmload, fuzz
replay, test-swarm and test-swarm-hw. Short CPU_SIM KVM tests passed
discovery, 4,800/4,800 stress frames, two RPC rounds, repair and rollback.
All four ordinary EFI SHA-256 values matched the M0/M1 reference.

| Image | SHA-256 |
|---|---|
| Ordinary | `7fed3f8ffdcadb82c9900451e17f0e93f6e40dee3b233dce9c2ed29a1d298433` |
| Qwen35 | `0f52663533954a277b6da79cfd877ebcbb2a59e0fd54df410171afe8b4b9d08b` |
| bmnet | `d03290cff7afdb80aea375e30bab660371d0473b956115fdfd180bbd173b365d` |
| bmload | `51fa7e40b204e904ef09356765a0876eec95645556fa566a06b71f39963bafc0` |
| SWARM_QWEN35.EFI | `ca0cd31a31c555914520456669c1767e3d73d1e89b08321f89e418ebe1571bf3` |

The packed GSP, 20,516,282,464-byte GGUF and 11,520,258,240-byte
PLE matched the previous input hashes. The [manifest](tests/live3term/media.json)
pins the ISO and ESP prefix retained for recording. A no-GPU virtio
boot loaded both shards and stopped at the expected missing GA102.
The hardware launch used Qwen4-35B-A3B UD-IQ4_XS, greedy decode,
CPU_SIM off and model_ready true on all nodes.

### Live exchange

Run `20261215T045012Z-1fca975c` started with `--auto-go`. Three
live socket consumers wrote ANSI output at 92 by 46. The host verified
42 signed status responses, one fault report, one patch and four messages
(SOS, result, ask, reply). The question and answer each matched the
sender's decoded COM1 bytes, the signed payload and the recipient's
authenticated RX event. Neither a new macOS recording nor a 60 fps
visual check was part of this rehearsal. Afterward the pane was adjusted
to wrap whole words and scroll whole rows. Its renderer was checked
against these UART records, with 78, 40 and 769 post-trigger tokens
respectively. The VM image and launcher were unchanged.

| Seconds after COM1 g | Observation from host monotonic logs |
|---:|---|
| 0.005 | Owner counted 2,475 failures over 2,501 inputs in Bank A. |
| 2.539 / 2.560 | Owner transmitted SOS with source and five vectors. Doctor accepted it. |
| 2.823 to 3.418 | Doctor streamed 78 diagnosis tokens. First answer ended in `PATCH: x * 100 / 2500`. |
| 3.454 / 3.456 | Signed patch sent and received. |
| 3.465 to 3.469 | Bank B compiled. Forward and reverse each passed 2,501/2,501. One swap from c88fa686 to 0fb6e337. |
| 3.480 | Fresh sample 484 at 141.0 tok/s raised the bar from 0% to 56%. No rollback. |
| 3.500 | Witness verified generation 2, sample generation, CRC change and 56% against the signed status. |
| 5.086 to 5.373 | Witness generated a 40-token question. Owner accepted it at 5.404. |
| 5.514 to 5.806 | Owner generated a 40-token answer to that question. |
| 5.836 / 5.842 | First byte of the Witness RX reply record / complete record verified. |
| 9.843 | Four-second final hold complete. The runner marked DONE and quiesced the network. |

The incident finished faster than the nominal 12-18 second video. A
three-second live view before the trigger gives about 12.8 seconds
including the hold. No token throttling. The Owner's generated phrase
"throughput rises" describes the displayed meter. The repair changes
the percentage calculation. It provides no evidence of a speedup.

### Receive accounting and recovery

The earlier residual meant the bounded RX pass still had work at its
deadline. The cause of that scheduling delay was not isolated. The live
path removes concurrent QMP frame capture, holds early deliveries until
all three RX rings are up, and limits each direction to a burst of four
at 100 frames/s. The 4 ms / 128-descriptor bounds and residual counter
remain in force. After quiescing, every switch delivery matched both
the DD count and RX frame count. All nodes reported zero residual,
RXO, bad, busy, skipped and missing events. No loss in 576 deliveries.
The highest of 42 status latencies was 498.497 ms, close to the
500 ms p99 limit. This is one successful measurement.

| Node | BAR0 C | Active decode tok/s | Sent to node / DD / RX | Drain p99 / max ms |
|---|---:|---:|---:|---:|
| Doctor, 81 | 49-59 | 133.8-155.5 | 186 / 186 / 186 | 1 / 12 |
| Witness, 41 | 44-53 | 140.2-155.5 | 178 / 178 / 178 | 1 / 7 |
| Owner, c5 | 50-64 | 127.1-162.5 | 212 / 212 / 212 | 1 / 11 |

SW TEL reported 22,398/24,576 MiB per card. PGRAPH sampling ranged
from 0 to 100%. Decode rates use the last 32 decode-step intervals.
Every guest logged fences, unload, BME off and ACPI S5. All three
exited 0 with guest-shutdown. Recovery in c5, 81, 41 order preserved
the original minors. All four original BDF/UUID pairs, nvidia,
persistence and snd_hda_intel were present. All three returned GPUs
passed CUDA vectorAdd. No new Xid or AER, all 36 assignment-window AER
files unchanged. Both units active/running with HTTP 200 on 3003/health
and 8188/queue. No VFIO group descriptors, QEMU or stage sockets left.

The Mac archive is under
`/Users/superalesha/dev/projects/agents/no-projects/frontier-ai-systems-2026-12/round4_2026-12-14/swarm_m4_hardware/live3term/`.
The hardware run directory holds `transcript.txt`, complete serial
streams and byte clocks, the three ANSI captures, PCI/QMP logs, journals,
`events.jsonl`, host snapshots and verified checksums. The preparation
directory holds the launcher log, audio check, builds and regressions.

## Original M4 qualification series

**M4 NO-GO.** Nine of nine single-card qualifications passed. The
two-node repair passed. One real three-node repair reached HEALED and
independent VERIFIED, but the Owner recorded one RX residual.
**0/3 clean three-node runs.** All GPUs returned to nvidia, all
assigned cards passed host CUDA and both services are healthy.
**GPU 1 HDMI audio at 41:00.1 was unbound at the end of this series.**
See the authorized recovery above.

## Final hardware results | 15 December, 04:43 MSK onward

### Why the guest stopped and what changed

Commit `4075002` assigned a distinct COM1 code to each of the 20
branches into sw_bad_run. The host checked all branch targets and
strings. One authorized diagnostic boot on c5 produced this line.

```text
SW NO-GO code=therm_valid net=1 ntok=1 raw=827 bar0_therm=00000000C00033C8 vram_cur=0000000567800000 vram_lim=00000005EFA00000 usable_fb=0000000600000000 ctx=65536 node=3
```

The guest reached its first decode and rejected the status bits of
BAR0 + 0x20460. It drained and entered S5. After driver recovery and a
passing CUDA test, ten read-only samples of that same c5 register under
the host driver showed bits 31:29 = 110 every time, with 44.97 to
45.13 C against a concurrent NVML reading of 43 C. The guest sample
decodes to 51 C. The prior predicate required bit 29 set. Commit
`e64acc0` accepts only the observed upper field
`(sample & 0xfffe0000) == 0xc0000000`. All ones, zero temperature
and 88 C or above still stop the run. This interpretation is empirical
for these GA102 boards. The sensors need not report identical values.

The first successful smoke after that fix exposed a second problem.
An accepted MTP token can be returned from a queue without launching
a kernel. Dividing by one such interval gave a spurious tps10 of
249559891. That boot is excluded from qualification. Commit
`46f5a16` uses the total TSC duration of up to 32 recent decode_step
calls and counts each token once. The display excludes prefill,
rendering and serial output. Only the graph input is capped at 2500
tenths of a token/s. The independent observer uses the same bound.
PGRAPH reports the fraction of busy wait samples or an instantaneous
busy bit when there were no wait samples. VRAM used is usable FB minus
the free M2 allocation range, including reservations.

### Single-card qualification

The first six boots used `46f5a16`. GPU 1, the two-node run and all
three-node boots used `e72a3d4`, which corrects the Doctor prompt
pointer after smoke (see the diagnostic cases below). All nine used
Qwen4-35B-A3B UD-IQ4_XS with the original nonempty PLE, physical GA102,
64 GiB per VM and the read-only virtio-blk path. The separate optical
boot prefix contains the EFI and GSP. The full image and payloads were
read back and hashed before assignment. Both no-GPU transport checks
passed. The host used a socketpair per e1000, separate std VGA,
a 128 GiB q35 hole, OVMF X-PciMmio64Mb=131072 and private tmpfs state.

| Host GPU, BDF, group, role | Cycle | READY s | QEMU exit s | BAR0 C | Smoke tok/s | PGRAPH % | S5 / host CUDA |
|---|---:|---:|---:|---:|---:|---:|---|
| 3 c5:00.0 18 Owner | 1 | 30.335 | 31.752 | 51 | 146.6 | 99 | PASS |
| 3 | 2 | 30.517 | 31.929 | 51 | 145.9 | 0 | PASS |
| 3 | 3 | 27.055 | 28.472 | 50 | 146.4 | 100 | PASS |
| 2 81:00.0 33 Doctor | 1 | 30.654 | 32.074 | 51 | 144.8 | 0 | PASS |
| 2 | 2 | 30.307 | 31.709 | 49 | 145.3 | 0 | PASS |
| 2 | 3 | 30.236 | 31.692 | 48 | 146.4 | 0 | PASS |
| 1 41:00.0 50 Witness | 1 | 32.518 | 33.930 | 44 | 145.8 | 0 | PASS |
| 1 | 2 | 29.189 | 30.582 | 51 | 145.2 | 0 | PASS |
| 1 | 3 | 30.468 | 31.892 | 47 | 145.1 | 0 | PASS |

Times use the launcher's monotonic detection of READY with a network
beacon and a stats line. Every guest reported 22398 MiB used out of
24576. COM1 shows FWSEC, GSP_INIT_DONE, M2, engine setup, 16 tokens of
real text and READY. Smoke prose varied across boots. It is separate
from the controlled token parity experiment. Each qualification sent
COM1 q, saw GSP unload, `SW FENCES FREE UNLOAD HALTED BME_OFF`,
guest-shutdown and exit 0. Each checked UUIDs, CPU-visible PCI state,
kernel events and a 50,000-element CUDA vectorAdd by UUID after rebind.

### GPU 2 parity and throughput

The instrumented EFI comparison ran on host 81:00.0. Both variants
retained the boot, measurement and shutdown code. During measurement
the baseline embedded the unmodified ordinary qwen35_bm.bin with the
swarm dispatcher inactive. The other embedded the SWARM engine and
polled during inference. The same RO payload served both VMs. The
fixed ChatML input included 540 copies of `a1` followed by a request
for the integers 1 through 500. It tokenized to 1142 tokens. A premature
EOS rejected a trial. The benchmark stored all 256 greedy IDs per trial
and accumulated TSC intervals inside decode_step.

| Repetition | Ordinary engine tok/s | Active swarm tok/s | ID mismatches, first 128 / full 256 |
|---|---:|---:|---:|
| 1 | 159.322 | 159.396 | 0 / 0 |
| 2 | 159.277 | 158.858 | 0 / 0 |
| 3 | 158.980 | 159.001 | 0 / 0 |
| 4 | 159.150 | 158.634 | 0 / 0 |
| 5 | 158.683 | 159.040 | 0 / 0 |
| Median | 159.149872 | 159.001329 | 0 / 1280 total |

The ratio was **99.9067%** against the 95% threshold. Five consecutive
baseline trials were paired by index with five consecutive active
trials in a second boot. They were not interleaved. The input and output
IDs, engine digests and exact timing are in bench/bench.inc,
bench/comparison.json and bench/build.log. The timed single-card
network load used ARP on the socketpair. All 895 requests received
replies. The last guest stats snapshot reported 894 DD and 894 RX
frames, peak 48, p99/max full drain gaps 1/6 ms and zero bad,
overflow, busy, skipped or residual counts. These trials did not time
concurrent inference on three boards or six HTTP conversations.

### Twenty diagnostic inputs

The input list in validation/reports.jsonl was fixed before inference,
SHA-256 `133ab41e757af681bd473e9632906d729e5ebd5fa8ca24c776e5206168acd890`.
It contains 20 distinct reports for the same early integer division
fault. Case 1 has the production five vectors and a measured tps10 of
1466 from qualification. The video has the same scenario and a different
dynamic value of 1204. Other inputs vary the vectors and live field.
The broken slot supplied the observations. This is a bounded sample of
one fault family.

An initial batch in cases/ failed 20/20 at the output length limit.
Clearing the HUD with REP STOSQ advanced RDI past the buffer, so the
model did not receive the intended prompt. Commit `e72a3d4` restores
RDI to sw_prompt on return. A native regression checks the returned
address, length, bytes and retry context. The invalid batch is preserved
separately. The corrected run used exactly the original input list.

The real GPU 2 Doctor used the production sw_generate path, greedy
ChatML with thinking disabled, a 96-token limit and 512 output bytes.
The template in swarm/prompt.inc requests one arithmetic expression
using x once, positive integers, multiplication, division and
parentheses. It describes the units and rounding, appends the report,
and on retry includes the previous expression and rejection receipt.
There is no target expression in the instruction. A separate native
process ran the production Tiny C slot for each answer, checked both
directions over 0..2500 and compared results independently. Retries
used the measured failure to construct the receipt. These 20 cases
test model output and the local slot, without claiming 20 signed
end-to-end repairs.

* First attempt **19/20**, cumulative through three **19/20**.
  The thresholds were 16 and 19. No invalid candidate was accepted.
* Cases 8, 10 and 16 passed with `(x * 4) / 100`, CRC 2e997c7d.
  The other 16 successes compiled to CRC 0fb6e337.
* Case 4 returned `(x * 4) / 25`. The forward test at x=7 observed
  1 instead of 0. Attempts 2 and 3 each reached 96 tokens, LENGTH.
  Bank A stayed active at generation 1, CRC c88fa686. See
  validation/pass{1,2,3}/scores.json for every answer and receipt.

### Real repairs and the recording

The preliminary two-node boot on 81 and c5 passed. Both models answered.
Node 1 produced `(x * 100) / 2500` on attempt 1 and verified generation 2,
CRC 0fb6e337, 52%. Both guests shut down and passed host CUDA.
This boot is separate from the three-node count.

In **one three-node boot**, all three physical boards answered. Each
guest saw its own virtual 01:00.0 (packed 256), distinct from the host
BDF and UUID in its journal. Every guest printed the full GGUF and PLE
load markers. The three load intervals overlapped by 7.5185 s. Each
process reported VmLck 67125072 kB. QMP and the EFI agreed on all
three BARs. The three smoke continuations began with "The journey begins
in the heart of a star." All 19 signed status responses had
`model_ready=true`, `sim=false`, BAR0 temperature and 22398/24576 MiB.
All six directions had a response by 0.5464 s after the last READY.
The largest and nearest-rank p99 observed HTTP request-data to
response-data interval was 13.776 ms, excluding the TCP handshake.

| Node | READY s | Smoke C / tok/s | Status C | Status tok/s | PGRAPH % | Age ms | Full drain p99/max ms | RX peak | DD / RX | Residual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 Doctor, GPU 2 | 31.063 | 53 / 146.8 | 59-60 | 116.7-136.9 | 100 | 1-2705 | 1 / 17 | 3 | 107 / 107 | 0 |
| 2 Witness, GPU 1 | 32.479 | 48 / 144.6 | 57-60 | 123.0-129.1 | 0-100 | 1-10 | 10 / 13 | 12 | 71 / 71 | 0 |
| 3 Owner, GPU 3 | 31.776 | 51 / 146.6 | 60-63 | 115.3-145.0 | 0-100 | 2-14 | 7 / 18 | 6 | 117 / 117 | **1** |

READY here uses COM1 timestamps from each launch. Ranges describe
signed observations. The Doctor stopped generating after answering,
so its displayed speed retained the last sample and its age grew.
The table uses the final periodic SW STAT for each node. The switch
enforced 100 frames/s and burst 16 per source-destination pair.
No guest reported a bad frame, RX overflow, TX busy, skipped sequence
or false OFFLINE. The Owner exhausted one bounded RX pass, first
visible at 2717 guest ms, with one recheck and one residual event.
That counter counts passes with work pending. It does not count
lost packets. There was no full switch versus DD loss measurement
at shutdown because the host assertion fired before the final
switch totals were saved. The strict clean-run check **failed**.

The verified transaction, from live1/events.jsonl and COM1, used run
`f93190f6efbd78bb36b2e7d71943687d`. Times below are relative to the
first three-screen capture, using the host monotonic clock. Event
times refer to host receipt and can trail the display.

| ms | Observation |
|---:|---|
| 528 | Witness saw signed FAULT, gen 1, c88fa686, sample 170, tps10 1303, bar 0. |
| 826-830 | Doctor received source `x / 2500 * 100`, five vectors and live [1204,48,0]. Owner sent SOS. |
| 1123 | Doctor COM1 printed `SW ANSWER 1 13 0 (x * 100) / 2500`. |
| 1329-1330 | Signed patch POST and accepted PATCHING receipt. |
| 1354 | QMP captured PATCHING at sample 258. |
| 1395 | Owner logged one A to B swap at sample 258 with 2501 forward and 2501 reverse passes. Gen 2, 0fb6e337. Bank A digest unchanged. HEALED followed at sample 259. |
| 1401 | First live column in the recording, 114.8 tok/s. |
| 1424-1458 | Witness saw sample 262, gen and sample_gen 2, tps10 1154 and 46%. It recorded confirmation 263643959 (0fb6e337). |
| 1521 | Twelve visible columns and Witness VERIFIED. The plot later filled all 32 columns. |

The switch checked SWM1 HMACs while the guests were running. Secrets
were ephemeral. The compressed capture preserves all 294 original
1280x800 QMP PPMs and their hashes. The MP4 contains all 98 triplets
in order, silent H.264, three screens side by side at native resolution
with 140 black lines above and below, no overlays or speed changes.
Each presentation time is the mean of the three request/response
midpoints relative to the first frame, rounded to milliseconds.
All 98 decoded timestamps matched and span 0 to 3948 ms. The maximum
within-triplet midpoint spread was 19.037 ms. PATCHING occupies a
single captured frame. No frame was held longer for readability.
This is the recorded functional repair, **0/3 clean runs accepted**.

| Mac file under swarm_m4_hardware/ | Frame (zero-based) or contents |
|---|---|
| `01_fault_3gpu.png` | 25, 1024 ms |
| `02_patching_3gpu.png` | 34, 1354 ms |
| `03_healed_3gpu.png` | 61, 2426 ms |
| `baremetal_swarm_3gpu_raw.mp4` | 3840x1080, SHA-256 `8a7b3bd0fe16db3a5eeb8b4df3388545c36f118924fbf002f792b5649a8f568a` |
| `events.jsonl` | Merged capture times, serial events, decoded signed exchanges and recovery observations |
| `media.sha256`, `video.json` | File hashes and timestamp verification data |

### Host recovery and the remaining audio failure

All three VMs received COM1 q, completed GSP event 0x100c result 0,
reported fences free, GSP halted and bus mastering disabled, powered
off through ACPI S5 and exited 0. No QMP RESET occurred. Host recovery
confirmed no open VFIO group descriptors, removed temporary ACLs and
cleared all overrides. Every GPU function rebound to nvidia and every
assigned UUID passed CUDA vectorAdd following this three-VM boot.
All three audio functions initially rebound. However, restoring in the
order c5, 41, 81 exchanged the original /dev/nvidia minors for 41 and
81. The persistence daemon reported open failures on those two BDFs.
The NVML command printed success as well as an error. Read-back
correctly rejected the disabled modes. window.sh exited its run loop
and restarted both user services.

A subsequent host-only recovery stopped those two services again,
temporarily isolated only 41 and 81, and rebound 81 before 41.
No guest started in that step. It recovered the original minor order
and enabled persistence. During this recovery **41:00.1 failed to bind
to snd_hda_intel with ENODEV**. A later explicit per-function retry
also failed. The device is still visible as 10de:1aef and unbound with
an empty override. The audio assertion stopped the recovery script
before the additional CUDA check on 41. The additional check on 81
passed. No further GPU assignments were made.

The host is running 5.15.0-185-generic. audio-state.log records exactly
32 HDA NVidia pcm=3 registrations since boot, including repeated
registrations of the same functions. Entry 32 is 81:00.1. The installed
snd-hda-intel.ko has a static probe index dev.25. Its azx_probe checks
for an index above 31 and returns -19 (ENODEV). The removal path does
not decrement that index. The count, observed error and module inspection
are consistent with exhaustion of this kernel's 32-probe limit.
See audio-limit.log, minor.log and audio-retry.log. The shared module
also owns 01:00.1. It was left loaded pending the subsequent approved
audio recovery window documented above.

At 05:29:40 MSK final-state.py exited 1 solely for that missing driver.
All four original BDF/UUID pairs were visible with persistence enabled.
The three assigned graphics functions retained flr, including after
the kernel default write on 81 and 41. All 36 AER files on the three
pairs and upstream ports were unchanged. No new Xid, AER or IOMMU
faults appeared. The kernel did log GPU audio detach warnings and
NVLink shutdown notices. There was no host reboot, shared bus reset,
global ID change, module unload or change to the host network.
No QEMU, VFIO group, temporary boot state, scratch media or lock
remained after cleanup. The original weights and boot media were
read only.

| Host BDF | UUID | Final state |
|---|---|---|
| 01:00.0 | GPU-87547215-f876-fd2b-9970-f899e1cb5dd5 | Excluded, never assigned |
| 41:00.0 | GPU-88c36ce2-6837-ea9e-d89a-d58def400bba | nvidia minor 2, 527 MiB, **.1 unbound** |
| 81:00.0 | GPU-380969c1-e71b-2045-c193-fd5a8e398a19 | nvidia minor 1, 1 MiB, .1 snd_hda_intel |
| c5:00.0 | GPU-f3f23280-5984-c476-1839-3c58cc305a02 | nvidia minor 0, 1 MiB, .1 snd_hda_intel |

The service checks found no active connections and an empty ComfyUI
queue before both stops. GPU 1 fell to 1 MiB each time. The two
windows started around 05:20:06 and 05:24:48 MSK, with start commands
for both services at 05:23:11 and 05:25:02. The final check found
ruach-studio.service PID 775211 and comfyui.service PID 775212 both
active/running, HTTP 200 on 3003/health (ok) and 8188/queue.
The second wrapper's `restored=0` includes the failed HDMI assertion.

### Build and evidence index

The four ordinary EFI hashes matched the M0/M1 references byte for
byte. verify, test-net, test-bmload, Tiny C, HTTP security, fuzz-replay,
test-swarm and test-swarm-hw passed. A post-run CPU_SIM KVM check
passed discovery, 4800/4800 normal frames in 8 seconds, recovery
after deliberate overload, two RPC rounds in six directions (26 status
responses, p99 and max 402.654 ms), first repair and rollback. These
short tests did not rerun the full earlier 600-second and 180-boot
campaigns. CPU_SIM measurements are separate from hardware results.

| Artifact | SHA-256 |
|---|---|
| M4.1 and GPU 2 qualification EFI | `41876f1d3a5b01dd4e6da8969b3618221fb9ab185865f1f2f7ffb9fad26a296b` |
| Corresponding RO ISO | `26103bcc7acaf003e52ac22d81ea98fe21db77f850c04665009d9d0756f0576f` |
| Final SWARM_QWEN35.EFI | `641e9fa8c5da33bf161b936d67cb6a7196f7b7ab70cf6e5bf01618515615b88c` |
| Final RO ISO | `c9d31ce4f2ac43a329bc7a0b874cc6f2b919437b57099d78bdcb289ee6059391` |
| Final optical prefix | `87890a217b1675da1180267e4232a8a0a658e495af962d9674f4573f5f40529f` |
| GGUF 20516282464 bytes | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| PLE 11520258240 bytes | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| GSP | `00da3fd9b41db8afd661c9dcec2a32a31d3c14b93e6d7112d4fb3f46876525ce` |

Each ID below is a directory under
`/mnt/nvme/projects/baremetal-swarm-ci/runs/` on the host and under
`/Users/superalesha/dev/projects/agents/no-projects/frontier-ai-systems-2026-12/round4_2026-12-14/swarm_m4_hardware/`
on the Mac. All 1022 manifest entries verified on the Mac. No media
or host-specific scripts were committed.

| Run ID | Contents | Files |
|---|---|---:|
| `20261215T014358Z-3cf622ea` | Diagnostic NO-GO and thermal samples | 82 |
| `20261215T015036Z-9421b553` | First READY with invalid single-interval speed | 78 |
| `20261215T015508Z-a19c0a67` | GPU 3, doctor/, bench/, cases/ and validation/ | 578 |
| `20261215T021020Z-ab34826f` | witness/, pair1/, live1/, media/, recovery, final-state.log and after-tests.log | 284 |

The following sections preserve the results of earlier attempts.

## Previous attempt | BAR matching, 04:35-04:36 MSK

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

## Original attempt | M4.0 implementation and limits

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

## Original attempt | Gates unreached in that run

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
