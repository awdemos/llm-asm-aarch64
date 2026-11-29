#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
job=${1:-verify}
[[ "$job" =~ ^[a-z]+$ ]]
if [[ "$job" != shell ]]; then exec </dev/null; fi
if [[ $(uname -m) == aarch64 ]]; then
  qemu=qemu-system-aarch64; machine=virt; console=ttyAMA0
else
  qemu=qemu-system-x86_64; machine=q35; console=ttyS0
fi
if [[ -r /dev/kvm && -w /dev/kvm ]]; then
  accel="-enable-kvm -cpu host"
else
  accel="-accel tcg,thread=multi -cpu max"
fi
$qemu $accel -machine "$machine" -m 3072 -smp 2 -no-reboot -nographic -monitor none -nic none \
 -virtfs local,path="$PWD",mount_tag=workspace,security_model=none,id=jev \
 -drive file=testbed/root.ext4,format=raw,if=virtio,snapshot=on \
 -kernel testbed/vmlinuz -initrd testbed/initrd \
 -append "console=$console panic=1 quiet root=/dev/vda rw init=/jev-init lsm=lockdown,capability,landlock,yama,apparmor,bpf jev_job=$job" | tee "${JEV_SERIAL_LOG:-runs/serial-$job.log}"
grep -aq '^JEV_GUEST_SUCCESS' "${JEV_SERIAL_LOG:-runs/serial-$job.log}"
