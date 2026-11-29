CC ?= cc
CFLAGS += -O2 -g -Wall -Wextra -Wno-unknown-pragmas -I bpf

# Architecture detection: eBPF is arch-neutral bytecode, but the clang
# target-arch define and vmlinux.h must match the running kernel.
ARCH := $(shell uname -m)
ifeq ($(ARCH),aarch64)
BPF_ARCH := arm64
else ifeq ($(ARCH),x86_64)
BPF_ARCH := x86
else
BPF_ARCH := $(ARCH)
endif

# Local dependency prefix for statically-built libbpf / json-c
# (override with DEPS_PREFIX=/path; system packages work too if present)
DEPS_PREFIX ?= $(HOME)/.local
CFLAGS  += -I$(DEPS_PREFIX)/include
LDFLAGS += -L$(DEPS_PREFIX)/lib -L$(DEPS_PREFIX)/lib64

all: src/warden src/parity_check

kernel/vmlinux.h:
	mkdir -p kernel
	bpftool btf dump file /sys/kernel/btf/vmlinux format c > $@

bpf/ebpf_jev.bpf.o: bpf/ebpf_jev.bpf.c bpf/ebpf_jev_common.h kernel/vmlinux.h
	clang -O2 -g -mcpu=v3 -target bpf -D__TARGET_ARCH_$(BPF_ARCH) -I kernel -I$(DEPS_PREFIX)/include -c $< -o $@

src/jev.skel.h: bpf/ebpf_jev.bpf.o
	bpftool gen skeleton $< name jev > $@.tmp && mv $@.tmp $@

src/warden: src/warden.c src/jev.skel.h bpf/ebpf_jev_common.h
	$(CC) $(CFLAGS) $(LDFLAGS) $< -o $@ -lbpf -lelf -lz

src/parity_check: src/parity_check.c bpf/ebpf_jev_common.h
	$(CC) $(CFLAGS) $(LDFLAGS) $< -o $@ -ljson-c -lm

check: src/parity_check
	./src/parity_check ml/out/ebpf_jev_model.bin ml/out/parity_vectors.json

.PHONY: all check
