# Three live UART panes

This is a rig-specific hardware test. Use an approved service window on
the four-3090 host. Before working on it, read /home/alexey/AGENTS.md.
The runner temporarily stops the two user services and binds the
allowlisted PCI pairs to VFIO. Each launch uses three more HDA probes.
It never reloads the audio module. Check the Linux 5.15 probe budget
before repeated runs. The module also owns the fourth HDMI function.

## Capture from the Mac

Run this in a control session and keep its output visible until PASS LIVE.
The command creates a new run directory with rig-task. Allow time for the
read-only media hashes, service stop, three VM boots and six signed
status exchanges. The capture window starts after READY_FOR_RECORD.

```sh
ssh alexey@192.168.1.3 'cd /mnt/nvme/projects/baremetal-swarm-ci/live3term && python3 -Bu run_live_3term_stage.py'
```

Open one command per Terminal.app window. Use 92 columns by 46 rows,
UTF-8 and a dark background. Each socket has one reader. There is no
historical output on connect.

```sh
ssh -tt alexey@192.168.1.3 'python3 -Bu /mnt/nvme/projects/baremetal-swarm-ci/live3term/swarm_live_pane.py --node 1 --stream /tmp/swarm_3term_stage/node1.sock'
ssh -tt alexey@192.168.1.3 'python3 -Bu /mnt/nvme/projects/baremetal-swarm-ci/live3term/swarm_live_pane.py --node 2 --stream /tmp/swarm_3term_stage/node2.sock'
ssh -tt alexey@192.168.1.3 'python3 -Bu /mnt/nvme/projects/baremetal-swarm-ci/live3term/swarm_live_pane.py --node 3 --stream /tmp/swarm_3term_stage/node3.sock'
```

Check for 3 COM1 streams connected. Start recording all three windows.
This trigger gives the audience three seconds to read the LIVE headers
before the incident. Omit the sleep for immediate dispatch. The delay
is entirely before the UART command. No token is paced.

```sh
ssh alexey@192.168.1.3 'test -f /tmp/swarm_3term_stage.ready && sleep 3 && touch /tmp/swarm_3term_stage.go'
```

Stop recording as soon as /tmp/swarm_3term_stage.done appears. It marks
the end of a four-second hold following authenticated receipt. Host
recovery continues. The control command must return zero and print
PASS LIVE. The next launch clears the previous completion marker.
After READY, the runner allows 600 seconds for the three connections and
trigger. A rehearsal uses --auto-go to attach three pane processes with
ANSI output saved in the run directory. --check only verifies preflight.

## Data flow and recovery

* Each SWC2 descriptor uses mode byte 4, mask 7, an ephemeral run ID and
  per-pair keys in private tmpfs. Mode 3 retains automatic repair.
  The guest starts the incident only on local COM1 g at node 3.
* The 16-token smoke precedes LIVE. SW TOK carries the origin tag
  (S smoke, B background decode, D diagnosis, Q question, R reply),
  token ID and exact hex piece. SW TEL reports die temperature, PGRAPH
  wait-loop fraction, allocated FB MiB, 32-step decode rate and sample
  age. Idle nodes display their last rate. Control characters cannot
  escape into terminal commands.
* A signed SOS triggers Doctor retrieval of the current fault report.
  A standalone expression or the final PATCH: line must pass the original
  expression grammar and both exhaustive passes. A replayed message
  cannot start another generation. Questions and replies are real model
  UTF-8 text limited to the existing 192-byte wire field.
* The host observes authenticated HTTP on isolated socketpairs, without a
  TAP, host bridge or listening TCP port. After the hold, COM1 f stops
  new requests and beacons. The runner waits for delivery accounting
  before COM1 q, checks GSP unload, disabled bus mastering, S5 and process
  exit. Each device journal records the preflight and rollback plan.
* Recovery releases VFIO handles and ACLs, clears overrides and binds
  c5, 81, 41 in the host's original minor order. A failed DMA release
  check leaves a .hold journal marker for operator review. Never force
  a bus reset. Wait for all driver, UUID, CUDA, kernel, service and HTTP
  checks before another take.
* Each run stores nodeN.serial, byte offsets and monotonic times in
  nodeN.serial.clock, QMP events, PCI inventory, events.jsonl, precheck,
  postcheck, transcript.txt and the pass marker. The complete UART files
  include token IDs and all telemetry. No key file is archived.

## Prepared media

Deploy this directory to /mnt/nvme/projects/baremetal-swarm-ci/live3term on the rig.
The supplied media.json pins the two read-only files prepared for this
window. The runner checks both SHA-256 values before stopping services.
The host needs Python 3.10+, KVM, pc-q35-jammy QEMU, OVMF 4M, OpenSSL,
pciutils, acl, psmisc, NVIDIA persistence, CUDA 12.8 vectorAdd and the
existing passwordless administrative commands used in host.py.
A fresh build on this host uses the baremetal directory, its existing
GA102 build prerequisites and a new empty rig-task scratch directory.

```sh
set -eu
model=/mnt/ssd/models/qwen4-35b-a3b-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS
mkdir -p "$RIG_SCRATCH_DIR"
test ! -e "$RIG_SCRATCH_DIR/swarm.iso"
test ! -e "$RIG_SCRATCH_DIR/esp.iso"
make SWARM=1 iso EFI_RELOC_FLAGS= GGUF="$model-00001-of-00002.gguf" \
  PLE_GGUF="$model-00002-of-00002.gguf" ISO_OUT="$RIG_SCRATCH_DIR/swarm.iso"
cd "$RIG_SCRATCH_DIR"
head -c 109051904 swarm.iso > esp.iso
chmod 400 esp.iso swarm.iso
openssl dgst -sha256 -r esp.iso swarm.iso
```

Verify the packed EFI, GSP, GGUF and PLE before pointing a new local
media.json at the fresh directory and digests. The 104 MiB prefix boots
from a read-only CD drive. All three VMs read the same 32,145,604,608-byte
ISO via virtio-blk and use their own 64 GiB RAM and OVMF variable stores.

## Live split-screen capture

Use a separate capture build. The ordinary SWARM=1 image still supports
the earlier UART workflow. Build the ISO as above, adding
`NASMFLAGS=-DSWARM_CINEMA` to `make SWARM=1 iso`. Use a fresh scratch
directory and keep the resulting manifest separate from media.json.
Set `cinema` to true in the new JSON alongside `dir`, `swarm.iso` and
`esp.iso`. The latter two values are the SHA-256 digests. Check that
the read-only boot CD contains the intended EFI and GSP, and that both
weight extents in the read-only virtio payload match the input shards.

This mode requires a new approved window. Recheck active clients, GPU
availability and HDA probe budget before a run. The December 15 reshoot
ended at 10 HDMI registrations since the approved module reload.
Recheck the live count before any further assignment. The script does not reload audio.
Allow at least 16 GiB free in the run filesystem for temporary PPMs.
Use the same host, working directory and launcher as above.

```sh
python3 -Bu run_live_3term_stage.py --check --media /path/to/cinema.json
python3 -Bu run_live_3term_stage.py --cinema --media /path/to/cinema.json
# After PASS LIVE and recovery, supply the printed run directory.
python3 -B encode_gop.py /path/to/run
```

* No Terminal clients or external go file are needed. After all six
  directed status exchanges the host starts parallel QMP screendumps
  and sends g to **Doctor** 3.5 seconds into the take. Only SWC2 mode 4
  is accepted by this build. P records carry the three generated roll
  calls. Each signed note must match the sender's tokens and each
  receiver's RX record. S and B are non-chat smoke and throughput work.
* The Owner's self-test starts after roll call. The UI follows the
  original authenticated patch route and exhaustive replacement tests.
  The Witness also requires CRC 0fb6e337. Waits between turns leave the
  scheduler running. No token sleeps, guest shell or HTTP model routes.
  The header is WM chrome. The stage takes local input on COM1.
* Each event starts with a host monotonic timestamp in seconds. GOP
  carries frame-zero time and the rate. Each frame carries node, index,
  deadline, QMP request and completion times. THEME reports preset,
  presentation through sfence, ticks/ms and RAM repaint in TSC ticks.
  The final hold is 5.8 seconds so the last reply has time in focus
  before the wide shot. The shutdown and recovery gates are unchanged.
* The encoder uses FFmpeg with libx264rgb lossless at 25 Hz. It leaves
  the source PPMs intact. Verify frame counts and RGB hashes before
  discarding temporary samples. External editing must preserve elapsed
  time and the same frame index on all three nodes.
