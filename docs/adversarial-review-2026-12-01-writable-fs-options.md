# Adversarial review: writable-FS options for the Phase-2 read-only bare-metal AArch64 OS

Date: 2026-12-01. M = this session (agent); R = background subagent (adversarial review); C = background subagent (independent challenger; C could not see R's findings so its verdicts are independent). Same model family (inkling-tf) for R and C — recorded limitation; findings here are synthesized from both passes plus the code — not independent verification. Context: read-only v1 FS (`02-baremetal-os/aarch64/fs.S`), no storage device yet, in-kernel LLM tool-calling is future work. Review is design-level: no write code exists; several findings are marked UNVERIFIED for that reason.

## Option A — write path in the linear-record FS (record overwrite, fixed-size records)

- [HIGH] security — no integrity/checksum on records; a corrupted/replayed checkpoint is indistinguishable from valid. No magic/digest today; initial fs.S checks only magic+range on read. Trigger: overwrite record mid-write (crash) → silent corruption of stored state. Fix: per-record magic+length+FNV/CRC32 checksum. Confidence: HIGH.
- [HIGH] correctness — no atomicity: naive byte-at-a-time record write, no journal/shadow slot; crash mid-record leaves untrusted bytes. Fix: shadow slot + commit marker + generation counter. Confidence: HIGH.
- [HIGH] abuse — prompt-injection via tool call: model is untrusted and the write tool would take (record_idx, src_buf, len) from generated text; nothing constrains record_idx or len beyond "inside the FS." Fix: fixed slot selector [0..N-1], validate len and region bounds at the API boundary, not in the backend. Confidence: HIGH.
- [HIGH] operational — rollback/no-backup: in-place overwrite destroys prior state with no recovery; fix: N slots + generation markers. Confidence: HIGH.
- [MEDIUM] security — no confused-deputy/ownership model: write path spends the same trust as any other model text; any record is writable. Fix: fixed range, plus per-slot generation + audit counters. Confidence: HIGH.
- [MEDIUM] correctness — length handling: `add x11, x1, x3; cmp x11, x10` bounds-checks `offset+len` but doesn't check len itself; overflow wrap-around at 2^64 is practically unreachable, but the missing explicit guard and missing 32-bit cap is recorded. Fix: hard upper bound on len + overflow check before any write. Confidence: HIGH.
- [LOW] performance — record copy is O(recsize), no journal = fast in-place write, expensive during crash recovery. Not the bottleneck. Confidence: MEDIUM.

**Verdict: REJECT as-is.** A linear-record write path without journal/shadow+commit, checksums, and slot-level intent bounds is not shippable as a safety story. Adding those turns it into (roughly) Option C and should not carry the wider "linear-record FS" scope.

## Option B — real write-capable filesystem (FAT / ext2)

- [HIGH] security/correctness — implementing a write-capable FAT/ext2 in pure asm, zero libc, single-EL1, is thousands of lines of fiddly, historically bug-laden logic (superblock/cluster/journal recovery). Any one bug is arbitrary kernel corruption. Confidence: HIGH.
- [HIGH] abuse — broad writable surface: with path strings/absolute paths and no canonicalization (a no-alloc pure-asm OS has no sane place for this), a model-controlled create/rename/delete can overwrite boot chain, model blob region, or persistence region. Structural escalation: A/C can clamp to a single region; B is designed to write "anywhere in the tree." Confidence: HIGH (risk pattern is known; not UNVERIFIED in-repo).
- [HIGH] correctness — no journaling by default; crash mid-write leaves an inconsistent tree requiring an fsck we don't have. Confidence: HIGH.
- [HIGH] operational — needs fsck, journal recovery, mount-time validation; none exists. Same as A, worse. Confidence: HIGH.
- [MEDIUM] security — FAT/ext2 paths expose model-controlled path strings; traversal needs canonicalization, a risky no-libc path. Confidence: HIGH. UNVERIFIED for this repo (no path code).
- [LOW] performance — FAT simple/fast; ext2 slower; both need a block driver that doesn't exist yet. All options are blocked by the missing driver; perf is not the deciding factor. Confidence: MEDIUM.

**Verdict: REJECT.** Highest risk, highest effort, weakest crash/integrity story, and structurally wrong to expose to an untrusted model. Not shippable in this repo/phase.

## Option C — separate narrow checkpoint write path (FS stays read-only)

- [MEDIUM] correctness — crash mid-write: needs explicit shadow-slot + commit-marker protocol; naive single-shot write leaves a valid-looking corrupt checkpoint. Fix and verify: temp region, checksum, flip valid marker only after verified write; validate checksum before any checkpoint load. Confidence: HIGH.
- [MEDIUM] security — integrity: none by default; needs per-checkpoint magic+length+checksum+generation counter. Confidence: HIGH.
- [MEDIUM] abuse — rollback / replay: a model-controlled write to the checkpoint region can carry an attacker-crafted state that is later loaded; needs monotonic generation + rejection of stale states. Confidence: MEDIUM-HIGH.
- [MEDIUM] security — tool args are untrusted: model-generated `(record_id, offset, len)` must be clamped (fixed slot range, explicit overflow/len guards, fixed region bounds — not "within the FS"). Confidence: HIGH.
- [MEDIUM] abuse — self-modification / backdoor channel: if the checkpoint blob is ever loaded as executable/loadable (KV-cache replay, adapter load), the writable checkpoint becomes a backdoor. Fix: strict separation of checkpoint region from any executable/loadable region; reject non-matching loads at boot. Confidence: HIGH. UNVERIFIED for this repo.
- [MEDIUM] operational — observability: design mentions no counters/audit log (write attempts, failures, generation, last seq). Fix: small counter area / log; cheap. Confidence: MEDIUM.
- [LOW] security — fixed slot selector (e.g., checkpoint id 0..N-1) gives a narrow surface by construction. Confidence: HIGH.
- [LOW] performance — one record copy + one checksum + one slot store; trivial. Confidence: HIGH.
- [LOW] correctness — model self-modification via the same blob: separation of format assumptions between read and write paths is the mitigation. Same as above.

**Verdict: ACCEPT direction, CONDITIONAL.** Strongest of the three; ship only with: fixed bounded region for writes, shadow+commit atomicity with generation counter, per-checkpoint magic+length+checksum validated on load, strict separation of checkpoint region from loadable/executable regions, fixed slot selector and explicit API-boundary length/overflow guards, and cheap audit counters. As-described (unspecified), it is a direction, not a safe implementation.

## Cross-cutting findings (all options)

1. Missing storage device driver — every persistence option depends on a storage/block backend that doesn't exist today. Not a design flaw; a precondition.
2. Argument-as-untrusted-input — the tool loop will pass model-generated `(path/offset/len)` through; every option needs an explicit overflow check and a hard upper bound on length at the API boundary (not just `offset+len <= size`). Missing in all three.
3. Self-modification channel — any writable blob that is later loaded (KV-cache, adapter, checkpoint replay) is a backdoor; loads must validate magic/version/checksum/generation and be rejectable.
4. Replay/rollback — an unauthenticated write path lets a malicious model overwrite state with stale/crafted values; monotonic generation + rejection of stale states is required.
5. Observability — audit log of (slot, generation, checksum, length) needed for a tool-call-driven system; currently absent from all three.
6. Writable region must never alias executable/image regions — a test/guardrail.

## Bottom line

- A: reject as-is; only salvageable with the machinery of C, at which point it's C.
- B: reject for this repo/phase; too much surface.
- C: accept direction, conditional on the constraints above. Do NOT approve any write path until the checkpoint format and the generation/checksum story are settled in writing.
