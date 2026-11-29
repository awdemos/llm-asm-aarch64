#!/bin/bash
# AArch64 variant of build.sh: identical guest, but the rootfs export,
# kernel extraction, and ext4 image creation all happen inside a root
# container so no host sudo is required (docker group membership suffices).
set -euo pipefail
cd "$(dirname "$0")"
image=debian:trixie-slim
cid=$(docker create --mount type=bind,src=/etc/ssl/certs/ca-certificates.crt,dst=/tmp/host-ca.pem,readonly "$image" sh -ec '
  sed -i s,http://deb.debian.org,https://deb.debian.org,g /etc/apt/sources.list.d/debian.sources
  apt-get -o Acquire::https::CaInfo=/tmp/host-ca.pem update
  export DEBIAN_FRONTEND=noninteractive
  apt-get -o Acquire::https::CaInfo=/tmp/host-ca.pem install -y --no-install-recommends ca-certificates linux-image-arm64 initramfs-tools busybox clang llvm bpftool libbpf-dev gcc libc6-dev make pkg-config python3 libjson-c-dev libelf-dev zlib1g-dev iproute2 tcpdump e2fsprogs
  k=$(ls /lib/modules | sort -V | tail -1)
  update-initramfs -u -k "$k"
  apt-get clean
')
trap 'docker rm "$cid" >/dev/null 2>&1 || true' EXIT
docker start -a "$cid"
test "$(docker inspect -f '{{.State.ExitCode}}' "$cid")" = 0
docker commit "$cid" jev-rootfs-arm64 >/dev/null
docker rm "$cid" >/dev/null
trap - EXIT
docker run --rm -v "$PWD:/out" jev-rootfs-arm64 sh -ec '
  k=$(ls /lib/modules | sort -V | tail -1)
  for opt in BPF_LSM DEBUG_INFO_BTF BPF_JIT CGROUPS; do grep -x "CONFIG_$opt=y" "/boot/config-$k"; done
  cp "/boot/vmlinuz-$k" /out/vmlinuz
  cp "/boot/initrd.img-$k" /out/initrd
  cp "/boot/config-$k" /out/config
  mkdir /stage
  for d in /*; do
    case "$d" in /proc|/sys|/dev|/out|/stage|/tmp|/run) ;; *) cp -a "$d" /stage/ ;; esac
  done
  mkdir -p /stage/proc /stage/sys /stage/dev /stage/tmp /stage/run
  mknod -m 600 /stage/dev/console c 5 1
  mknod -m 666 /stage/dev/null c 1 3
  install -m755 /out/guest-init /stage/jev-init
  truncate -s 5G /out/root.ext4
  mkfs.ext4 -q -F -d /stage /out/root.ext4
'
chmod 644 vmlinuz initrd config root.ext4 2>/dev/null || true
echo "testbed arm64 image ready: $(ls -la vmlinuz initrd root.ext4 | awk '{print $5, $9}' | tr '\n' ' ')"
