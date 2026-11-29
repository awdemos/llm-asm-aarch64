#!/bin/bash
set -eu
uname -r
[[ $(uname -r) == 6.12* ]]
cat /sys/kernel/security/lsm
grep -qw bpf /sys/kernel/security/lsm
echo
mkdir -p kernel
if [[ ! -f kernel/vmlinux.h || $(cat kernel/release 2>/dev/null) != "$(uname -r)" ]]; then
bpftool btf dump file /sys/kernel/btf/vmlinux format c > kernel/vmlinux.h.tmp
mv kernel/vmlinux.h.tmp kernel/vmlinux.h
uname -r > kernel/release
fi
if grep -qw jev_job=boot /proc/cmdline; then exit 0; fi
# 06-arm-kernel-surgeon jobs (workspace root is 05-ebpf-jev; the surgeon's
# runs dir is shared as a second 9p mount when launched from 06's Makefile)
if grep -qw jev_job=kallsyms /proc/cmdline; then
    mkdir -p /mnt/surgeon
    mount -t 9p -o trans=virtio,version=9p2000.L surgeon /mnt/surgeon
    cat /proc/kallsyms > /mnt/surgeon/kallsyms.txt
    sync
    exit 0
fi
if grep -qw jev_job=panic /proc/cmdline; then
    echo 1 > /proc/sys/kernel/sysrq
    echo c > /proc/sysrq-trigger
    exit 1
fi
# 06 M4: trigger the crash; only reached if the surgeon patched it away
if grep -qw jev_job=survive /proc/cmdline; then
    echo 1 > /proc/sys/kernel/sysrq
    echo c > /proc/sysrq-trigger
    echo "SURVIVED_CRASH"
    exit 0
fi
make
if grep -qw jev_job=demo /proc/cmdline; then exec bash testbed/demo-guest.sh; fi
if grep -qw jev_job=shell /proc/cmdline; then exec bash -i </dev/console >/dev/console 2>&1; fi
bash testbed/verify.sh
