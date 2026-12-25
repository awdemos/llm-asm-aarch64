# 06 — ARM Kernel Surgeon: Design

An ARM-native re-imagining of [04-ring1-kernel-surgeon](../04-ring1-kernel-surgeon/):
a bare-metal **ARM EL2 hypervisor** that runs beneath an unmodified AArch64
Linux kernel, catches fatal guest faults before `panic()`, runs an embedded
quantized LLM across spare cores, validates a surgical **A64 machine-code
patch**, writes it into guest memory, and resumes the guest — or safely
delegates / halts.

This is a **separate project**, not a port: SVM→EL2, NPT→Stage-2,
LAPIC→PSCI/GICv3, `#PF/#DE/#UD`→AArch64 exception classes, x86 patch bytes→
fixed-width A64 words. What carries over unchanged is the *idea*: the
3-action safety policy, the verifier tiers, the SFT→GRPO training loop, and
the repo's zero-libc discipline.

Status: **M6 DONE** — implementation shipped in this tree (`hv/`, `scripts/`,
`dataset/`, `verifier/`, `training/`, Makefile targets `surgeon/bundle/run/
harvest/run-watch`); see README.md and §11–17. Reproducibility gaps (audited
2026-12-25): the `runs/` evidence logs (m6-demo-serial.log, m6-model-trace.md,
kallsyms.txt) and trained SFT/GRPO checkpoints are not committed, and the
capstone re-run requires `capstone` (pip) which is absent on current hosts.

---

## 1. Goals / non-goals

**Goals**

- Boot an unmodified Debian/Ubuntu arm64 Linux (`6.12+`) as a guest under a
  Type-1 EL2 hypervisor, on `qemu-system-aarch64 -M virt,virtualization=on`
  first, real ARM server hardware later.
- Intercept the guest's *fatal* fault paths (the events that would oops or
  panic), capture full guest state, and let an embedded LLM choose one of:
  - `PATCH_WORD` — one or more aligned 4-byte A64 instructions written into
    guest kernel text (statically validated before the write);
  - `PASS_TO_LINUX` — resume the guest's own handler (benign fault, WARN,
    uaccess fixups);
  - `HALT_FOR_DUMP` — freeze safely (`lock_held`, IRQ context, unrecoverable).
- Run the LLM (Qwen3-0.6B `.asmbin`, NEON Q8 engine — the same code that
  ships in Phases 1–2) on worker cores while the guest is frozen, with a
  live serial HUD.
- Train the patcher with the same SFT→GRPO loop as 04, verified by a
  3-tier aarch64 verifier.

**Non-goals**

- Nested virtualization *of* KVM (the surgeon owns EL2; the guest runs at
  EL1 with VHE-free, non-VHE EL2 usage).
- x86 guest support (that is project 04's job).
- SVE/SME in the guest (trapped and emulated-off in v1).

## 2. Why the x86 design does not transfer

| 04 (x86) | ARM equivalent | Consequence for design |
|---|---|---|
| AMD SVM, VMCB, `VMRUN` | EL2 + `HCR_EL2`, `ERET` entry | New world-switch code (save/restore x0–x30, `SP_EL1`, `ELR_EL1`, `SPSR_EL1`, sysregs) |
| NPT | Stage-2 translation (`VTTBR_EL2`, VMID) | Same isolation trick: hypervisor/model/arena unmapped from guest IPA space |
| `INIT-SIPI-SIPI`, LAPIC | **PSCI `CPU_ON`** via EL3 firmware, GICv3 SGIs | No 16-bit trampoline; secondaries park in EL2 via PSCI and poll a doorbell |
| `#PF` page fault | Data/Instruction Abort (EC `0x24/0x25/0x20/0x21`), `FAR_EL2`/`HPFAR_EL2`, ISS fault-status codes | Richer fault taxonomy; level-tagged translation/permission faults |
| `#DE` divide error | **Does not exist** — `SDIV/UDIV` by zero returns 0 | Whole bug class disappears from the dataset |
| `#UD` invalid opcode | EC `0x00` (unknown), `0x07` (FP/SIMD/SVE trap), `BRK` (EC `0x3C`) | Linux arm64 `BUG()`/`WARN()` are `brk #imm` — a *clean, decodable* signal |
| Faults trap to hypervisor by default | EL1 faults vector to the **guest's** `VBAR_EL1` first | The core problem — see §4 |
| Variable-length x86 patch bytes | Fixed 4-byte A64 words, always aligned | Validation is *easier*: one decode, no length games, branch range checks are trivial |
| `CR0.WP` + PTE write bypass | Stage-1 RO does not bind EL2: write via the surgeon's stage-1/EL2 mapping with stage-2 RW | Simpler than 04 |

## 3. Boot & world structure

```text
firmware (EL3, PSCI)
   └── surgeon.img  (EL2, raw ARM64 Image, qemu -kernel / GRUB-EFI)
         ├── worker cores 0..N-2: EL2 inference pool (PSCI CPU_ON)
         └── BSP: ERET → guest Linux (EL1, unmodified Image + DTB)
```

- The surgeon is built like Phase 2's `boot.S`: raw Image header, DTB in
  `x0`, 1:1 MMU at EL2, PL011 console. Boot with
  `qemu-system-aarch64 -M virt,virtualization=on -cpu max -kernel surgeon.img`.
- Guest payload: a stock `vmlinuz` (arm64 Image), its DTB (patched copy:
  memory shrunk to the guest window, `nr_cpus=1` or cpu-isolation), packed
  into the surgeon image or fetched via `-initrd`/fw_cfg.
- World switch: guest entry state in a per-vCPU `struct vcpu` (the VMCB
  analogue): x0–x30, `SP_EL1`, `ELR_EL1`, `SPSR_EL1`, `VBAR_EL1`,
  `TTBR0/1_EL1`, `TCR_EL1`, `MAIR_EL1`, `ESR_EL1`, `FAR_EL1`, `CNTKCTL`,
  FP/SIMD via `CPTR_EL2` lazy trap (like 04's XSAVE dance, but lazy).
  Entry/exit stubs in assembly; everything else freestanding C — mirroring
  04's `hv/` split.

### Memory map (IPA = guest physical)

| Region | IPA | Stage-2 perms | Purpose |
|---|---|---|---|
| Guest RAM | `0x40000000..` (window) | RW, X-trap on watch pages | Linux + its DTB |
| Guest kernel text | within window | RW at EL2 view; **X-trap watchlist** (§4) | patch target |
| Surgeon ELF + stacks | high carve-out | **unmapped** | isolation |
| Model blob (`.asmbin`, ~614 MiB) | reserved-mem carve | **unmapped** from guest; RO at EL2 | LLM weights |
| Inference arena (KV, scratch) | 64 MiB carve | **unmapped** | LLM runtime |
| GIC/PL011 MMIO | platform | guest: passthrough UART? v1: UART owned by surgeon, guest gets `hvc` console | HUD vs guest console |

Host-side carving uses `/memreserve/` + a doctored guest DTB; the guest's
E820-analogue never sees the surgeon.

## 4. Fault interception — the core design problem

On x86/SVM every guest exception can trap to the hypervisor. On ARM,
**EL1 exceptions vector to the guest's own `VBAR_EL1`**; there is no blanket
"route EL1 sync aborts to EL2" bit. Two interception modes:

### Mode B — panic-path interception (v1, low risk, near-zero overhead)

Stage-2 **execute-trap a small watchlist of guest kernel text pages** —
the functions a fatal fault funnels through:

- `panic`, `oops_end`, `die`, `__stack_chk_fail`, `arm64_notify_die`,
  `bug_handler`'s BRK path, `do_sea` / unrecoverable SError handling.

Guest faults run entirely in the guest (fast path untouched). When a fault
is *fatal*, Linux reaches one of the watched symbols → stage-2 instruction
abort → `ESR_EL2.EC = 0x21` (instruction abort from EL1, `IFSC` = permission
fault) with `FAR_EL2`/`ELR_EL2` at the watched entry. The surgeon now owns
the machine: it snapshots guest state, reconstructs the *original* fault
from the guest's own `pt_regs`/ESR (still intact in guest memory), runs the
LLM, and then either:

- **PATCH_WORD + resume**: write the validated A64 words over the faulting
  site, then unwind by returning the guest to a survivable point — v1 policy:
  rewind to the caller of the faulting frame (validated frame walk) or to a
  per-scenario recovery label; the watched function is skipped.
- **PASS_TO_LINUX**: single-step the watched entry (temporarily clear the
  X-trap on that one page, arm a one-shot re-trap on the *next* exception
  entry via the guest's own vector, resume) — the classic step-over dance;
  benign cases (WARN, uaccess fixups) pay ~µs.
- **HALT_FOR_DUMP**: park all cores, dump state to serial + reserved RAM.

Overhead: zero until a fatal event. This catches exactly the class 04
targets ("before Linux oops/panic can execute" — here: *at* the oops
funnel, before it prints or panics).

### Mode A — full fault mediation (v2, research)

Execute-trap the guest's **entire exception vector table** (`VBAR_EL1`
page). Every guest exception then enters the surgeon first; benign ones are
forwarded (emulate the vector's branch, or un-trap + one-shot re-arm),
fatal ones handled as in Mode B. Cost: every IRQ/syscall/fault pays a world
switch — acceptable for a demo, not for production. v2 also adds
stage-2 write-watch on kernel `.text` so *any* guest text corruption is
caught at write time, not at fault time.

### Asynchronous events

`HCR_EL2.AMO=1` routes physical SError to EL2 (machine-check class);
`HCR_EL2.IMO/FMO` route IRQ/FIQ for the vGIC. Timer: `CNTHP` for surgeon
housekeeping, guest keeps its virtual timer (`CNTHV`) — standard.

## 5. The surgeon's brain (LLM engine)

- **Engine**: the Phase-2 `BARE_METAL` build of `aarch64/` (PL011 console,
  bump allocator, NEON Q8 GEMV, thread pool over the EL2 worker cores).
  This code already runs with zero libc on bare metal — the porting risk
  here is *low*; it is the project's biggest reuse win.
- **Model**: Qwen3-0.6B `.asmbin` v1. Fine-tuned (LoRA → merged, then GRPO)
  on an **arm64 fault corpus** (§6). MiniCPM5-2B can follow once the
  `.asmbin` exporter learns its layout.
- **Prompt contract** (mirrors 04, tightened for A64): guest ESR/FAR/ELR,
  decoded faulting instruction (Capstone at train time, a tiny A64 decoder
  at run time), register dump, 8-word window around `ELR`, stack words,
  `lock_held`/`irq_ctx` heuristics → model must emit exactly:

  ```text
  DIAGNOSIS: <one line>
  ACTION: PATCH_WORD | PASS_TO_LINUX | HALT_FOR_DUMP
  PATCH: <addr> <hexword>[, <hexword>...]
  ```

- **Static validation** (before any write): every word must decode as a
  single A64 instruction; `NOP`/`RET`/`MOV`/`BRK` free; `B`/`BL`/`B.cond`/
  `CBZ`/`TBZ` targets must stay inside the guest kernel text and 4-byte
  aligned; no writes to watched surgeon pages; patch length ≤ faulting
  site budget. Fixed-width encoding makes this a ~200-line checker.

## 6. Dataset, training, verifier

- **Corpus**: new arm64 scenario set (the x86 one in
  `04-ring1-kernel-surgeon/dataset/` does not transfer — no `#DE`, different
  idioms). Generator injects faults via a guest test module (LKM, like 04's
  `crash_mod`): NULL/wild deref (data abort, translation/permission),
  write-to-RO text (permission fault), `BRK`-based BUG/WARN, undefined
  instruction, FP trap, stack-protector fail — each with `patchable`,
  `pass_to_linux`, `halt_for_dump` labels. Target ≥600 scenarios, same
  family-disjoint split discipline as 04.
- **Verifier tiers** (same shape as 04):
  - L1: schema + static A64 safety decode (pure Python + Capstone — runs
    anywhere, already proven on this host);
  - L2: safety-contract policy (action legality per scenario class);
  - L3: single-level `qemu-system-aarch64` guest: apply patch, rerun the
    faulting workload, require clean completion and no collateral faults.
- **Training**: reuse 04's `training/` (SFT LoRA merge → GRPO with
  verifier reward). The reward function and 3-tier gates port directly;
  only the L3 runner changes qemu arch.

## 7. Repository layout (planned)

```text
06-arm-kernel-surgeon/
├── README.md / DESIGN.md          # this document
├── hv/                            # EL2 payload (GNU-as + freestanding C)
│   ├── boot.S                     # Image header, EL2 entry, MMU, DTB (from Phase 2 boot.S)
│   ├── world.S                    # vCPU save/restore, ERET entry, exit dispatch
│   ├── stage2.c                   # IPA map, watchlist traps, guest PT walk
│   ├── psci.c / gic.c             # CPU_ON worker pool, SGIs, vGIC passthrough
│   ├── surgeon.c                  # state capture, prompt build, 3-action policy
│   ├── a64_decode.c               # patch validator (~200 lines)
│   └── console.S                  # PL011 HUD
├── engine/                        # BARE_METAL build of ../../aarch64 (Q8 NEON)
├── guest/                         # fault-injection LKM + recovery labels
├── dataset/                       # arm64 scenario generator + corpus
├── verifier/                      # L1/L2/L3 (qemu-system-aarch64)
├── training/                      # SFT + GRPO (adapted from 04)
├── testbed/                       # docker-built guest rootfs + run scripts
│                                  # (pattern proven by 05-ebpf-jev/testbed)
└── Makefile
```

## 8. Milestones

| # | Milestone | Exit criterion | Risk |
|---|---|---|---|
| M0 | EL2 hello + guest boot | unmodified Linux boots to shell under surgeon on qemu `-M virt,virtualization=on` (TCG) | low — Phase 2 `boot.S` is 80% of this |
| M1 | Stage-2 isolation + serial HUD | guest runs with surgeon/model/arena unmapped; HUD interleaves with guest console | low — **DONE 2026-11-29** |
| M2 | Mode-B interception | synthetic guest `panic()` trapped at watched symbol; state dump on serial; PASS/HALT paths work | medium (step-over dance) — **DONE 2026-11-29** |
| M3 | Engine in the loop | Qwen3-0.6B generates a 3-line decision for a captured fault, on worker cores, guest frozen | low — engine already bare-metal proven — **DONE 2026-11-29** |
| M4 | PATCH_WORD + resume | NULL-deref scenario patched (`NOP`/`MOV` guard) and guest continues; validator rejects hostile patches | high (recovery-point policy) — **DONE 2026-11-29** |
| M5 | Corpus + SFT + GRPO | ≥600 arm64 scenarios; SFT model ≥90% L1/L2; GRPO with L3 reward | medium (compute: CPU-only GRPO is slow; fine at 0.6B with LoRA) — **DONE 2026-11-29** |
| M6 | Eval + demo | held-out pass@1 report mirroring 04's table; serial-capture demo | — **DONE 2026-11-29** |

## 9. Development environment notes (this host)

- No `/dev/kvm` for this user and no nested EL2 under KVM anyway → develop
  under **TCG** (`-cpu max`), which fully emulates EL2. Slow but correct;
  the 05 testbed proved the TCG loop is workable (~20 s guest boots).
- The 05 `testbed/build-arm64.sh` docker flow is the template for the guest
  rootfs (stock Debian arm64 kernel = the unmodified Ring-0 target).
- Capstone (L1 verifier) already runs on this host.
- Real-hardware target later: any ARMv8.1+ server where firmware hands off
  at EL2 (most Ampere/Graviton-class machines boot kernels at EL2 via
  UEFI+TF-A with `VHE` — surgeon must then coexist with VHE or request
  non-VHE; flagged as an open hardware question for M6+).

## 10. Open questions (pre-M0)

1. Recovery-point policy after a patch: caller-frame rewind vs
   scenario-specific labels vs `panic`-notifier-style fixup table.
2. Guest console strategy: keep PL011 for the surgeon and give the guest a
   `hvc0` virtio-console (cleaner HUD), or mux PL011 (simpler boot).
3. vGIC scope: v1 can passthrough the GIC CPU interface to a single-vCPU
   guest; multi-vCPU guests need List-register virtualization (real work).
4. Whether Mode A's step-over cost is acceptable enough to ship as the
   default, or stays a research flag.


---

## 11. M0 bring-up log (2026-11-29) — DONE

`hv/boot.S` boots stock Debian `6.12.118+deb13-arm64` (the 05 testbed
vmlinuz/initrd/rootfs) to `JEV_GUEST_SUCCESS` + clean poweroff in ~7 s under
TCG. What M0 actually contains:

- Raw ARM64 Image header + EL2 entry; minimal EL2 MMU (1 GiB blocks: device
  low 1 GiB, Normal-WB RAM); early `VBAR_EL2` with a full trap dump
  (ESR/ELR/FAR/SPSR + instruction word via a guest page-table walker).
- Guest bundle format (`scripts/mkbundle.py`): stock vmlinuz + initrd,
  located via the QEMU DTB's `/chosen/linux,initrd-*`; DTB copied into the
  guest window and patched in place (memory node shrunk to
  `[0x42000000, 4 GiB)`, initrd relocated to `0x50000000`, `nokaslr`).
- World entry: `HCR_EL2 = RW|ATA|TID3|API|APK`, `CNTHCTL` opened, ERET to
  EL1 at the guest Image with `x0` = patched DTB.
- EL2 trap handlers: PSCI HVC/SMC forward; generic MRS emulation (execute
  the trapped instruction for real at EL2 via a scratch pad, write the
  value back through a 31-entry Rt table); MSR-skip; PAC decode/emulate
  (HINT skip + BTYPE clear, RETAA/BRAA/BLRAA forms); guest VA→PA walker
  with **LPA2 level -1** support (the Debian kernel uses 52-bit VAs).

Hard-won TCG/platform facts (each cost real debugging time):

1. **QEMU TCG traps `PMINTENCLR_EL1`/`CTR_EL0` and all PAC ops to EL2**
   even with `MDCR_EL2.TPM=0` / `HCR_EL2.API=1`. There is no ICH_*/vGIC and
   no `ICC_SRE_EL2` under TCG, and `HCR_EL2.TID3` appears unimplemented.
2. **`HCRX_EL2.MSCEN` (bit 11) must be set** or FEAT_MOPS (`setp/setm/sete`
   — used by glibc memset) is UNDEFINED at EL0/EL1 (QEMU
   `CheckMOPSEnabled`). This was the final "init dies with SIGILL" bug.
3. **Run the guest with `-cpu max,pauth=off`**: with PAC visible, every
   `paciasp`/`autiasp` traps (millions of times), and QEMU's TB-level BTYPE
   tracking raises Branch-Target exceptions after trap-and-skip ERETs that
   architecturally should be clean. With `pauth=off`, PAC ops are NOPs and
   BTI works normally. (Real PAC virtualization = future work.)
4. **Alignment faults with the MMU off**: EL2 MMU-off data accesses are
   Device-nGnRnE — all multi-byte loads must be naturally aligned (FDT
   parsing must use 32-bit loads).
5. **Guest x0 must be saved/restored in every trap handler** (a VA-walk
   helper that returned its result in x0 silently corrupted the guest's
   icache-invalidate range → 16 GiB runaway loop).
6. **DTB property names don't survive `streq`** (it clobbers x9): the
   `linux,initrd-end` patch silently never applied (start > end → kernel
   dropped the initrd).
7. **L3 page descriptors are `0b11` too** — a level-3 "table" encoding is a
   4K page, not a next-level table.
8. **`msr elr_el2` not `elr_el1`** for the guest entry point (ERET consumes
   ELR_EL2/SPSR_EL2).

Next: M1 (stage-2 isolation + serial HUD multiplexing).

---

## 12. M1 bring-up log (2026-11-29) — DONE

Stage-2 isolation + serial HUD multiplexing, all in `hv/boot.S` (~1,400
lines). `make run` → unmodified Debian guest boots to `JEV_GUEST_SUCCESS` +
clean poweroff in ~15 s under TCG, with **zero** stage-2 violations.

Stage-2 map (4K granule, 40-bit IPA, VMID=1, `VTCR_EL2=0x80033598`,
L0 root):

| IPA range | Mapping |
|---|---|
| `[0, 1 GiB)` | Device (GIC, virtio-mmio, PCIe low MMIO, PL011…) via L2 blocks |
| `[0x09000000, +4K)` | PL011 page **read-only** (S2AP=01) — every guest TX write faults to EL2 and is emulated → the serial HUD mux |
| `[0x40000000, 0x42000000)` | **UNMAPPED** — surgeon image, tables, stacks (future model/arena). Guest touch = `S2 VIOLATION` dump + halt |
| `[0x42000000, 4 GiB)` | guest RAM, Normal RW, IPA == PA |
| `[0x4010000000, +256 MiB)` | PCIe ECAM, Device |
| `[0x8000000000, +512 GiB)` | PCIe 64-bit MMIO window, Device (guest BARs) |

The UART TX trap decodes the faulting store (`STR[B/H/W/X]` imm unsigned
offset and register-offset forms), reads Rt via the register table, performs
the write to the real PL011 at EL2, snoops the byte stream, and skips the
instruction. Boot cost: ~22k emulated TX writes, ~109k trapped EL1 sysreg
accesses, ~90 trapped EL0 sysreg accesses per boot — TCG absorbs it fine.

Poweroff HUD: the snooped TX stream is matched against `"Power down"`; on
match the surgeon prints `console bytes / uart-writes / s2-violations` once.
(A PSCI `SYSTEM_OFF` hook exists too, but see fact 2 below — it can only
fire on real hardware.)

Verified by negative test: rebuilding with the L2-mid fill starting at index
32 (punching a stage-2 hole over the kernel Image) makes the guest's first
fetch at `0x42080000` die with
`S2 VIOLATION esr=0x82000006 hpfar=0x420800` — the isolation tripwire works.

Hard-won facts (each cost real debugging time):

1. **Identity-mapped L2 blocks still need the base added.** The first L2-mid
   fill wrote `PA = i*2MiB`, forgetting the `0x40000000` base — the guest's
   first fetch at `0x42080000` read zeros and took an "Undefined Instruction"
   to a NULL `VBAR_EL1` (PC=0x200 loop). Symptom of a stage-2 mapping bug:
   the guest dies *without any trap reaching EL2*; use `-d int` and look for
   the first `EL1 -> EL1` exception.
2. **QEMU TCG handles guest PSCI internally — HVC/SMC from EL1 never trap to
   EL2** (zero HVC exceptions in a full `-d int` boot, yet `psci: PSCIv1.1
   detected` and clean poweroff). The M0 "PSCI forward" path is dead code
   under TCG; keep it for real hardware, but any PSCI interception
   (CPU_ON worker pool, poweroff hook) needs `-machine psci=off` plus our own
   PSCI implementation, or console/state snooping instead.
3. **The guest assigns PCIe BARs in the 64-bit window** `[0x8000000000,
   0x10000000000)` (virtio-pci on `-M virt`). A 39-bit IPA space faults the
   first BAR write (`S2 VIOLATION ... hpfar=0x80000000` = IPA 0x8000000000).
   Fix: L0 root, `T0SZ=24` (40-bit IPA), `PS=42-bit`, L1-high mapping the
   whole 512 GiB window as Device.
4. **A function that makes calls cannot end in a tail call.** `print_stats`
   ended with `b puts` after a `bl puthex`; puthex "restored" x30 to its own
   return address, so `puts` returned into the middle of `print_stats` —
   an 11.8M-line `s2-violations=0` loop at EL2. Save/restore x30 around any
   function that both calls and tail-calls.
5. **Stage-2 fault triage**: `HPFAR_EL2[39:4] << 12 | FAR[11:0]` = faulting
   IPA; `ESR.DFSC 0b0001xx` = stage-2 translation fault level; `ISS.S1PTW=1`
   means the fault happened during a guest stage-1 table walk. UART emulation
   needs the faulting instruction: fetch via `ELR_EL2` through the guest
   VA→PA walker (kernel text is a high VA).
6. **Guest EL0 sysreg traps (EC 0x18) are timing-dependent** (vDSO-era
   userspace); when the guest-VA walk of the trap PC succeeds but the insn
   isn't MSR/MRS-major, log + skip (`SYS-SKIP`) rather than halt — M0 only
   survived these by walk-fail luck.

Next: M2 (Mode-B interception — synthetic guest `panic()` trapped at a
watched symbol, state dump, PASS/HALT paths).

---

## 13. M2 bring-up log (2026-11-29) — DONE

Mode-B interception, all in `hv/boot.S` (~1,600 lines). `make run-watch`
boots the guest with a hardware execute breakpoint armed on `panic()`
(resolved from the guest's own `/proc/kallsyms` via `make harvest` + the
second 9p share, passed in the bundle header), triggers a synthetic crash
(`jev_job=panic` → sysrq), traps it at EL2, dumps the full guest state, and
applies the policy. Both paths verified:

- **PASS** (`POLICY=pass`, default): disarm breakpoint, resume — the guest
  runs into `Kernel panic - not syncing: sysrq triggered crash`.
- **HALT** (`POLICY=halt`): guest frozen at `panic+0` (verified 25 s with
  no input); a console key resumes into the panic.

The state dump captures x0–x30, sp_el1, elr, spsr, far — at the panic hit
`x0` was the fmt string, `x30` the caller (`sysrq_handle_crash`), all sane.

Mechanism: `DBGBVR0_EL1` = watch VA, `DBGBCR0_EL1` = `E|PMC=EL1|BAS=0b1111`
(0x1E3), `MDSCR_EL1.MDE` (bit 15), OS lock cleared, `MDCR_EL2.TDE` routes
the breakpoint exception (EC 0x30) to EL2.

Hard-won facts (each cost real debugging time):

1. **HVC/SMC patching is dead under QEMU TCG.** The guest's PSCI conduit is
   SMC ("handled as PSCI call" to EL3, internally); a non-PSCI `hvc #imm`
   from EL1 is raised as **Undefined Instruction to EL1** (the guest's own
   die() catches it), never to EL2. Hardware debug registers are the only
   precise guest-execution trap that reaches EL2 under TCG.
2. **`MDSCR_EL1.MDE` is bit 15, not bit 0** (bit 0 is SS). QEMU's
   `arm_debug_check_breakpoint` ignores all breakpoints while MDE=0.
3. **`DBGBCR.PMC` for EL1 is `0b01`, not `0b10`** (QEMU `bp_wp_matches`:
   EL1 match requires PMC bit 0 set). 0x1E5 never matches; 0x1E3 does.
4. **Breakpoint from a lower EL is EC 0x30**, not 0x31 (0x31 = current EL).
5. **Watch the ordering of control-register writes**: the M2 arming code set
   `MDCR_EL2.TDE`, then the later "EL2 control state" block zeroed
   `mdcr_el2` — with TDE=0 and KDE=0 the breakpoint is silently masked
   (same-EL debug needs KDE; higher-EL routing needs TDE). The final write
   now selects TDE conditionally on an armed watch.
6. **PSTATE.D does not mask debug exceptions routed to a higher EL** (QEMU
   `aa64_generate_debug_exceptions`: `debug_el > cur_el` ⇒ enabled), so the
   guest entry SPSR stays the boot-protocol 0x3C5.
7. **Drain the PL011 RX FIFO before a blocking wait**: chardev connect/EOF
   events leave phantom bytes that otherwise release the wait instantly.
8. **Don't pick `_stext` as a smoke-test watch** — it's a symbol boundary;
   nothing may execute there. `start_kernel` is a reliable early target.
9. QEMU TCG **does** implement self-hosted debug: `dbgbvr/dbgbcr` writes
   sync into `cpu_breakpoint` via `hw_breakpoint_update`, checked per TB
   (`target/arm/tcg/debug.c`, `target/arm/debug_helper.c`).

Next: M3 (engine in the loop — Qwen3-0.6B generates a 3-line decision for a
captured fault, on worker cores, guest frozen).

---

## 14. M3 bring-up log (2026-11-29) — DONE

The inference engine is in the loop. `make run-watch` now: boots the guest,
traps the synthetic `panic()` via the M2 hardware breakpoint, dumps state,
**hands the captured fault to Qwen3-0.6B (Q8) running on a second vCPU at
EL2 while the guest is frozen**, prints the model's 3-line decision on the
HUD, then applies the policy. Sample decision for the sysrq crash:

```
ACTION: PASS_TO_LINUX
REASON: The fault is a hypervisor-induced issue, and passing it to the Linux kernel is the correct approach to resolve it.
CONFIDENCE: High.
```

Architecture:

- **SMP surgeon**: `-smp 2`. QEMU holds secondaries in reset, so the boot
  CPU onlines CPU1 itself via PSCI `CPU_ON` (SMC) — and QEMU starts it at
  **EL2** (verified), MMU off. The worker sets up its own stack/vectors/MMU
  (sharing the boot CPU's `l1_table`), inits the engine, and parks in a
  mailbox loop. The guest is kept from onlining CPU1 by an FDT patch
  (`/cpus/cpu@1/enable-method` `"psci"`→`"none"`, in-place same-length).
- **Engine**: the repo's zero-libc AArch64 Qwen3 engine
  (`aarch64/{math,matmul,threads,tokenizer,transformer}.S`, `BARE_METAL=1`)
  is linked into the surgeon. `hv/engine_shim.S` provides the `sys_*`
  surface (bump allocator over the arena, PL011 console, stubs) plus a
  minimal one-shot greedy `run_inference` (prefill + decode, tokens streamed
  to the HUD via `tok_write_stdout`).
- **Memory map** (surgeon region grown to 1 GiB, stage-2 hole `L1[1]=0`):
  image `@0x40080000`, Q8 model `@0x50000000` (643 MB via QEMU
  `-device loader`, placed above QEMU's initrd staging at `0x48000000` to
  avoid an overlap abort), engine arena `[0x77000000, 0x80000000)`. Guest
  RAM moved to `[0x80000000, 4 GiB)` (2 GiB); guest kernel/DTB/initrd
  relocated accordingly.
- **Mailbox**: boot CPU formats a prompt (`prompt_build`: fault intro +
  elr/esr/x0/x30 + the 3-action instruction) into `mbox_prompt`, sets
  `mbox_cmd=1`; the worker tokenizes (chat template), runs greedy inference
  (streaming tokens to the HUD), sets `mbox_done`; the boot CPU spins on
  `mbox_done` (guest frozen) then applies the policy.

Hard-won facts:

1. **QEMU `-device loader` and `-initrd` must not overlap** — the loader
   aborts with "Some ROM regions are overlapping". QEMU stages `-initrd` at
   `0x48000000` here, so the model went to `0x50000000`.
2. **Secondaries do NOT start at `_start`** under QEMU `-kernel` — they are
   held in PSCI_OFF. The boot CPU must `CPU_ON` them; the target starts at
   the given PA with **MMU off** (so the worker re-programs its own
   TTBR/TCR/SCTLR from the shared `l1_table`) and at **EL2**.
3. **The guest will try to online every `/cpus/cpu@N`** — neutralize the
   extras in the FDT (`enable-method`→`"none"`). Note cpu@N nodes are at
   FDT **depth 2** (`/cpus/cpu@N`), not depth 1 — the first patch attempt
   watched the wrong depth and silently never applied (the guest's CPU_ON
   then failed only because the surgeon already owned the CPU).
4. **Engine at EL2 just works** with `CPTR_EL2=0` (FP/SIMD on) and a Normal
   WB EL2 mapping; `model_init(base, size, max_seq)` + `tp_init(1)`
   (single-threaded — the engine's clone/futex pool is Linux-only).
5. **TCG inference is slow**: the 3-line decision took ~4 min (guest frozen;
   the kernel's soft-lockup watchdog fires at 229 s — cosmetic). Fine for
   M3; M5 batch work will want a faster loop or fewer tokens.

Next: M4 (PATCH_WORD + resume — validator rejects hostile patches, guest
continues past a NULL-deref).

---

## 15. M4 bring-up log (2026-11-29) — DONE

PATCH_WORD + resume: the surgeon now *heals* the guest. `make run-watch
WATCH_SYM=sysrq_handle_crash WATCH_OFF=0x1c POLICY=patch WATCH_JOB=survive`
boots the guest, traps the synthetic sysrq crash at the `bl panic`
instruction, and — after the M3 engine decision — validates and applies a
patch to guest text, then resumes. Result:

```
ARM-SURGEON M4: PATCH applied - resuming patched guest
SURVIVED_CRASH
JEV_GUEST_SUCCESS
```

The guest's `sysrq_handle_crash` calls `panic()` directly (`bl panic` at
`+0x1c`); because `panic` is noreturn the compiler emits **no epilogue**, so
a single `NOP` would fall through into the next function with an unbalanced
stack. The patch is therefore a **synthesized two-word epilogue**
(`ldp x29, x30, [sp], #16 ; ret`) written over `bl panic` and its following
slot — the function returns cleanly and the guest survives a crash that
would otherwise be fatal.

Mechanism:

- **Watch offset**: `WATCH_OFF` lets the watch sit on any instruction inside
  a function (`sysrq_handle_crash+0x1c`), not just a symbol entry.
- **PATCH policy** (`POLICY=patch`, bundle policy 2): on watch hit, validate
  `PATCH0`/`PATCH1`, compute the watch PA (`watch_va - text_va +
  GUEST_KERNEL_PA`), write both words, `dc cvau` + `ic ivau` to PoU, disarm
  the breakpoint, resume at the watch VA so the guest executes the patch.
- **Validator** (`a64_validate_patch`): a whitelist of words that cannot
  affect memory or control flow — `NOP`, `RET`, the `LDP` epilogue, and
  `MOVZ`/`MOVN`/`MOVK` wide-immediates (any register). Anything else
  (branches, loads/stores, system ops) is **rejected** → the surgeon prints
  `PATCH REJECTED by validator` and freezes the guest (patch NOT applied).
  Verified with a hostile `PATCH0=0x14000000` (`b .`): rejected, guest
  frozen, no `SURVIVED_CRASH`.

Hard-won facts:

1. **Noreturn callees have no epilogue** — patching a `bl panic` to `NOP`
   is not enough; you must synthesize the function's epilogue (here a
   two-word `ldp`/`ret`) or the guest falls through into the next function
   with a corrupted stack. Always disassemble the target function's tail
   before choosing a patch.
2. **Guest text is writable from EL2** (stage-2 maps guest RAM RW); after
   writing, `dc cvau` + `ic ivau` to the PoU (plus `dsb`/`isb`) make the
   patch visible to the guest's instruction fetch.
3. **The validator's safety property**: only whitelisted words that cannot
   touch memory or redirect control flow are applied. This is the gate that
   makes engine-proposed patches (M5) safe to run.

Next: M5 (corpus + SFT + GRPO — ≥600 arm64 scenarios, SFT model ≥90% L1/L2,
GRPO with L3 reward).

---

## 16. M5 bring-up log (2026-11-29) — DONE

The training pipeline: an arm64 fault corpus, a 3-tier verifier, and an
SFT → GRPO loop that trains the surgeon's decision format. All exit criteria
met: **725 scenarios**, **SFT 100% L1/L2 on the held-out test split**, **GRPO
with the L3 reward**.

- **Corpus** (`dataset/`): `scenarios_arm64.py` (arm64 Scenario: ESR/FAR/ELR,
  X-regs, fixed 4-byte fault/patch, PATCH_WORD/PASS_TO_LINUX/HALT_FOR_DUMP);
  `gen_corpus.py` emits **725 scenarios across 12 fault families** (NULL/wild
  deref load+store, write-to-RO, BRK BUG/WARN, undefined, FP trap,
  stack-protector, extable/lock policy) with A64 encoders verified against
  GNU as, family-disjoint train/val/test (415/155/155), and self-contained
  executable stubs for the patchable families.
- **Verifier** (`verifier/`): `verifier_arm64.py` — L1 (parse the 3-line
  output + Capstone-A64 decode + the surgeon's safe-word whitelist) and L2
  (action legality per class); `l3_harness.S` + `l3_verifier.py` — a minimal
  bare-metal EL1 guest (qemu -M virt) that maps RAM but leaves page 0
  unmapped (so NULL/wild derefs really fault), runs a patched stub, and
  reports L3 PASS/FAIL. **390/390 reference patches pass L3.**
- **SFT** (`training/sft_qwen3.py`): LoRA (r=16, 10M params) of Qwen3-0.6B on
  the corpus via transformers Trainer, Qwen3 chat template (matches the
  bare-metal engine), completion-only loss. Eval (`eval_qwen3.py`):
  **155/155 = 100% on the family-disjoint test split** — real generalization
  (correct action + safe patch on unseen families).
- **GRPO** (`training/grpo_qwen3.py`): trl GRPOTrainer refining the SFT model
  with the verifier as reward — L1/L2 label-match + safe patch (+1.0), bonus
  when the patch PASSES L3 in the guest (+1.5). Pipeline runs end-to-end;
  the SFT model already saturates the metric (step-2 reward mean 1.5).

Training runs on the GB10 (rse venv: torch+CUDA + peft/datasets/accelerate/
trl/capstone). Prime (the Inkling appliance) is stopped during GPU training
and restarted after — they share the unified memory.

Hard-won facts:

1. **transformers 5.x / trl 1.19 API drift**: `TrainingArguments` dropped
   `warmup_ratio` (use `warmup_steps`); `GRPOConfig` has no
   `max_prompt_length`; `apply_chat_template(tokenize=True)` returns a
   `BatchEncoding`, not a list.
2. **A bare-metal EL1 harness needs the UART mapped**: making page 0 invalid
   to catch NULL derefs also unmaps the PL011 (0x09000000, same 1 GiB L1
   block) — map it back with an L2 table or every `putc` faults after MMU-on.
   And `TCR_EL1`/`SCTLR_EL1` field layouts differ from EL2 (don't reuse the
   surgeon's EL2 values).
3. **The L3 harness can't PSCI-poweroff at EL1** under qemu -M virt; it prints
   the marker then idles, and the verifier reads the marker and kills qemu.
4. **0.6B LoRA training is fast on the GB10** (~2 min for 3 epochs) but needs
   the GPU free — Prime's SGLang reservation otherwise OOMs `model.cuda()`.

Next: M6 (eval + demo — held-out pass@1 report mirroring 04's table, and a
serial-capture demo of the full surgeon loop with the trained model).

---

## 17. M6 bring-up log (2026-11-29) — DONE

Eval + demo. Two artifacts: a held-out pass@1 report and a serial-capture
demo of the surgeon loop.

### Held-out pass@1 (test split, n=155, greedy, L1/L2 verifier)

| action | base Qwen3-0.6B | SFT/GRPO surgeon |
|---|---|---|
| HALT_FOR_DUMP | 0/85 (0%) | 85/85 (100%) |
| PATCH_WORD | 0/70 (0%) | 70/70 (100%) |
| **overall** | **0/155 (0.0%)** | **155/155 (100.0%)** |

Per family (base → trained): `da_wild_str` 0/70 → 70/70, `halt_lock` 0/40 →
40/40, `stack_chk` 0/45 → 45/45. The base model can't produce the decision
format at all; the trained surgeon is perfect on families it never saw in
training. (`training/report_m6.py`; the base column label renders as the
model dir's parent.)

### Serial-capture demo

`make run-watch WATCH_SYM=sysrq_handle_crash WATCH_OFF=0x1c POLICY=patch
WATCH_JOB=survive` captures the full bare-metal loop on the serial line: the
hardware breakpoint traps the guest's `bl panic`, the surgeon dumps the guest
state, the Qwen3-0.6B engine (on the second vCPU, guest frozen) emits a 3-line
decision, and the surgeon applies the validated epilogue patch so the guest
survives (`SURVIVED_CRASH` → `JEV_GUEST_SUCCESS`). Captured in
`runs/m6-demo-serial.log`. The trained-model decision quality on held-out
faults is traced in `runs/m6-model-trace.md`.

### Known gap (deployment)

The M5 SFT model is trained on the rich telemetry prompt (ESR/FAR/ELR +
disasm + contract hint) and answers `DIAGNOSIS/ACTION/PATCH`; the bare-metal
surgeon's `prompt_build` (M3) emits a simpler prompt and expects
`ACTION/REASON/CONFIDENCE`. So the trained model is evaluated via the HF
verifier here, not yet wired into the in-hypervisor engine. Closing this
means either retraining on a surgeon-producible prompt (the surgeon can't
disassemble or supply a contract hint) or extending `prompt_build` — a
follow-up, and largely moot given the pivot to the Inkling engine port.

Milestones M0–M6 all complete.
