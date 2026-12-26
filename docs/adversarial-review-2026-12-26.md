# Adversarial review — 2026-12-26

- Scope: session changes since the v1.1.0 merge — `33aa025..c1a291b` limited to
  `05-ebpf-jev/testbed/build.sh`, `02-baremetal-os/aarch64/os_constants.inc`,
  `02-baremetal-os/aarch64/kernel.S`, `02-baremetal-os/aarch64/drivers.S`,
  `05-ebpf-jev/ml/regen_aux_leaves.py`, `05-ebpf-jev/.gitignore`,
  `05-ebpf-jev/testbed/README.md`, `docs/upstream-merge-2026-12-25.md`
  (frozen diff: 191 lines, scratch `review-scope.diff`).
- Protocol: bundled v1.1 default (repo `ADVERSARIAL_REVIEW.md` is a historical
  v1.0 review record with no Version line — treated as background, not rules).
- Roles: M (author, no edits during inner loop; independent spot-verification),
  R (reviewer, ThinkingCap-Qwen4-35B-A3B-Q4_K_M, mac tier), C (challenger,
  ThinkingCap-Qwen4-35B-A3B-NVFP4, deep tier). Limitation: no truly independent
  model family available on this host; M spot-verified every load-bearing
  finding against source before acceptance.
- Repo state during review: `c1a291b`, tree clean.

## Findings (final, post-reconciliation)

1. [LOW] operational — F1 — testbed/build.sh:8-28 — CA-bundle leak window:
   `ca_bundle` mktemp'd before the cleanup trap existed; failures in between
   leaked `/tmp/host-ca-*.pem`. R reproduced; C graded MEDIUM→LOW (public data,
   failure paths only). FIXED: full trap installed immediately after mktemp.
2. [MEDIUM] correctness — F2 — testbed/build.sh:35 — setuid-strip guard
   `find ... 2>/dev/null || true` swallowed every error (non-GNU find, EPERM,
   missing stage); setuid-1000 binaries would ship with zero diagnostics →
   guest "must be superuser". Premise verified by probe (tar -xp as non-root
   preserves 4755, owner downgraded, tar exit 0). FIXED: suppression removed +
   post-condition check that fails the build loudly if setuid/setgid bits
   remain. C2 found the first post-condition form (`find | grep -q .`)
   inverted silently under pipefail at >=~160 matches (N1); hardened to
   `find -print -quit` command substitution and re-verified at 300-file scale.
3. [MEDIUM] correctness — F3 — testbed/build.sh:39-44 — mixed-privilege runs
   abort mid-build. R's mechanism partly wrong: C probed that unprivileged
   `install` succeeds onto root-owned files; first real abort is the bare
   `cp ... config` (:41), then `truncate` on root-owned root.ext4. Conclusion
   (abort after expensive container phase) stands. FIXED: fail-fast
   writability check for vmlinuz/initrd/config/root.ext4 before the container
   phase, clear message; all installs normalized to `install -m644`.
   Probe-verified (rc=1 with message).
4. [LOW] operational — F4 — testbed/build.sh:43-44 — no rollback: truncate
   destroyed last-known-good root.ext4 before mkfs. C: unchanged context line,
   regenerable artifact → LOW. FIXED anyway: build `root.ext4.new`, atomic
   `mv -f` on success.
5. [LOW] operational — F5 — build.sh:15 unpinned `linux-image-amd64` vs
   guest-run.sh:4 hardcoded `6.12*` assert. C: trigger wrong (Debian stable
   keeps one kernel series; point releases stay 6.12.y; a series bump fails
   loudly at the apt stage). NOT FIXED — accepted residual, documented.
6. [LOW] operational — F6 — build output depends on host privilege state
   (sudo keeps setuid root-owned binaries; non-sudo strips + bakes uid).
   FIXED: documented in testbed/README.md "Reproducibility note".
7. [LOW] correctness — F7 — build.sh:9 hardcoded host CA path. C mechanism
   correction: GNU `readlink -f` exits 0 on missing final component; `cp` is
   the failing step. FIXED: probe list (ca-certificates.crt,
   pki/tls ca-bundle, ssl ca-certificates) with one clear error.
   Probe-verified (on this host the first path hits directly, via a symlink
   into /etc/pki; the fallback list covers hosts without it).
8. [LOW] correctness — F8 — drivers.S:2 + docs:136-138 — stale "syscon
   poweroff" header; rationale claimed "0x09000010 is UART0 IBRD" but
   os_constants.inc:9 puts IBRD at 0x24 → 0x09000024; 0x09000010 is a
   reserved PL011 slot. M independently confirmed (doc error was ours).
   Removal itself verified safe (zero SYSCON refs, clean aarch64 assembly).
   FIXED: drivers.S header + merge-doc rationale corrected. (Commit message
   24780b5 is immutable history; noted here.)
9. [LOW] correctness — F9 — regen_aux_leaves.py:78 `assert` stripped under
   `python -O`; bounded by verify.py:98-102 re-check. FIXED: explicit
   shape/dtype check + sys.exit.
10. [LOW] correctness — F10 — regen driver cross-check covers channel 0 only
    (512/2048 values). C: structurally forced (trees.py ABI carries no
    channel-1-3 reference); minimum rint distance 0.0084 quantifies drift
    risk. NOT FIXED — no stronger check exists against the committed bin;
    accepted residual, documented.
11. [LOW] operational — F11 — tracked npy is a drift channel nothing checks
    (verify.py validates structure only; no CI invokes regen). NOT FIXED —
    regen fails loudly by design when run; accepted residual, documented.
12. [LOW] correctness — F12 — build.sh:37-38 empty /lib/modules → `k=""` →
    obscure grep failure under set -e. FIXED: explicit guard. Probe-verified.

## Challenger misses

- MISS-1 [REJECTED] — C claimed `testbed/config` tracked despite .gitignore:20.
  `git ls-files 05-ebpf-jev/testbed/` shows it is NOT tracked; the ignore rule
  is live and rebuilds keep the tree clean. Rejected with evidence.
- MISS-2 [ACCEPTED, FIXED] — regen driver wrote the tracked npy non-atomically
  (np.save in place, no re-read). FIXED: temp file + re-read equality check +
  rename. (First fix attempt hit the np.save `.npy`-suffix pitfall — temp now
  `gbdt_aux_leaves.tmp.npy`; caught by running the driver, not by review.)

## C2 post-fix re-review (fix diff c1a291b..63668d8)

Verdict: 10/10 fixes FIXED-VERIFIED against the full current files, no
regressions vs pre-fix behavior; bash -n clean; report claims checked
(two overstatements corrected above). New findings, all addressed:

- N1 [LOW, FIXED] setuid post-condition inverted silently under pipefail at
  >=~160 matches (probe sweep: 11/20 fired at 160, 2/20 at 300). Hardened to
  `find -print -quit`; 20/20 at 300 files.
- N2 [LOW, FIXED] cleanup trap aborted before `rm -f "$ca_bundle"` when
  `docker rm` failed (probe: leak confirmed). `|| true` on trap lines.
- N3 [NIT, FIXED] unreadable temp npy left the .tmp.npy behind; now unlinked
  with a clear exit (benign either way: gitignore covers the name).
- N4 [NIT, FIXED] stale docstring claimed the npy "was never committed";
  corrected to the tracked-via-negation fact.

## UNVERIFIED (carried, not dropped)

- U1 full end-to-end build.sh not re-run during R's pass (isolated repros
  only). Post-fix full rebuild + guest verify: see Verification below.
- U2 which daemon build.sh talks to (linuxbrew docker vs podman); `:ro,z`
  behavior under rootless uid mapping unverified.
- U3 generate_dataset determinism verified on this host/Python only.
- U4 tz=0.125 is the grid minimum; true optimum may sit outside [0.125, 8].
- U5 np.save header version is host-numpy-dependent (v1 verified here).
- U6 QEMU behavior of writes to 0x09000010 never runtime-verified (moot).
- U7 sudo credential expiry mid-run between detection and use.
- New corroboration: testbed/README.md names the committed-artifact environment
  (`envs/train-cpu`, PyTorch 2.15.0 CPU) — consistent with the torch-version
  finding that committed rt=0.6243 was not bit-reproducible under 2.16.0.

## Reconciliation

- C verdicts: ACCEPT 8 (2,6,7,8,9,10,11,12), MODIFY 4 (1→LOW, 3 mechanism
  fix, 4→LOW, 5→LOW+trigger fix), REJECT 0, NEEDS_EVIDENCE 0.
- M spot-verification: F1, F2, F3, F5, F8, F12 confirmed against source;
  F8 corrected our own merge doc.
- Fixed: F1, F2, F3, F4, F6, F7, F8, F9, F12, MISS-2 (10 items).
- Accepted residuals with reason: F5, F10, F11 (documented above).
- Rejected with evidence: MISS-1.
- No CRITICAL/HIGH findings; the only MEDIUM (F2) is fixed with a probe-
  verified post-condition.

## Per-lens verdicts

- security: COVERED — quoting/injection review of every build.sh expansion;
  sudo detection; CA handling (public data, no secret exposure); tar trust
  chain (digest-pinned image, GNU tar refuses absolute/`..` paths); setuid
  semantics verified by probe. No findings above LOW after reconciliation.
- correctness: COVERED — repros produced for F1,F2,F3,F7,F12; tar setuid /
  exit-code behavior produced; kernel.S + os_constants verified by zero-ref
  grep and clean clang aarch64 assembly; regen driver run end-to-end twice
  (incl. from-scratch dataset regen) with bit-exact sha256 match.
- operational: COVERED — trap-window and rollback analysis; reproducibility
  across privilege states and torch versions; kernel-pin analysis (C's
  correction: stable keeps one series); git tracking verified via
  git ls-files / check-ignore.

## Verification (post-fix)

- `bash -n build.sh`: clean.
- Guard probes (scratch probe.sh): fail-fast rc=1 with message; strip positive
  path clean; setuid post-condition fires loudly rc=1; CA fallback resolves;
  k guard fires; zero /tmp leak after failed probe runs. Caveat (C2, N2):
  the cleanup trap aborted mid-way when `docker rm` failed, skipping the CA
  removal — hardened with `|| true` on the trap's docker/stage lines and
  re-probed (trap now reaches the end; no leak).
- Setuid post-condition at scale (C2, N1): old `find | grep -q .` form
  inverted 90%+ of runs at 300 files under pipefail; hardened form verified
  firing 20/20 at 300 files (no pipe, no SIGPIPE).
- `regen_aux_leaves.py` re-run: ok, npy byte-identical (git status clean),
  atomic-write path exercised.
- Full rebuild + guest verify (systemd unit adv-verify, 2026-12-26 20:51):
  BUILD_OK, VERIFY_EXIT=0, JEV_GUEST_SUCCESS present in
  05-ebpf-jev/runs/serial-verify.log, guest powered down cleanly; container
  still ships linux-image-6.12.122+deb13 (corroborates F5 correction).

## Not checked

- Runtime behavior of the aarch64 bare-metal kernel beyond selftest (no KVM
  aarch64 guest here; TCG gen path covered separately 2026-12-26).
- Upstream (alesha-pro) CI or consumers of the removed SYSCON constants.