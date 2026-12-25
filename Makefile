NASM    := nasm
LD      := ld
OBJCOPY := objcopy

# x86-64 links must be arch-explicit so they also work on AArch64 hosts
X86_LD  := $(LD) -m elf_x86_64

LDFLAGS := --gc-sections -s -z noexecstack -z noseparate-code
BUILD   := build

# Portable defaults (override on CLI, e.g. make inference FAST_Q8=0)
FAST_Q8 ?= 1
MODEL   ?= models/qwen3-0.6b-q8_0.asmbin
DATA    ?= data/tinyshakespeare.txt
SMP     ?= 16
RAM     ?= 2G
CMDLINE ?=

# Stamp file tracks FAST_Q8 compile-time toggle so toggling rebuilds cleanly
FAST_Q8_STAMP := $(BUILD)/.fast_q8_$(FAST_Q8)

# --- Shared x86-64 NASM modules ---
SHARED_DIR := shared
AFLAGS     := -f elf64 -DFAST_Q8=$(FAST_Q8) -I$(SHARED_DIR)/

# --- Phase 1: Qwen3-0.6B Linux Inference Engine (12 KB static ELF) ---
P1_DIR  := 01-qwen3-inference
TARGET  := $(BUILD)/asm-llm
TEST    := $(BUILD)/test_math

P1_SHARED_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/threads.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/transformer.o

P1_OBJS := $(P1_SHARED_OBJS) $(BUILD)/main.o

TEST_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/test_math.o

# --- Phase 2: Bare-Metal Bootable LLM OS (22 KB Multiboot 1 kernel) ---
P2_DIR     := 02-baremetal-os
OS_BUILD   := $(BUILD)/os
OS_ELF64   := $(OS_BUILD)/asm-llm-os.elf64
OS_ELF     := $(BUILD)/asm-llm-os.elf
OS_ISO     := $(BUILD)/asm-llm-os.iso
OS_AFLAGS  := -f elf64 -DBARE_METAL -DFAST_Q8=$(FAST_Q8) -I$(SHARED_DIR)/ -I$(P2_DIR)/
OS_LDFLAGS := -m elf_x86_64 -T $(P2_DIR)/linker.ld --gc-sections -s -z max-page-size=0x1000 -z noexecstack

OS_OBJS := \
	$(OS_BUILD)/boot.o \
	$(OS_BUILD)/drivers.o \
	$(OS_BUILD)/runtime.o \
	$(OS_BUILD)/smp.o \
	$(OS_BUILD)/kernel.o \
	$(OS_BUILD)/math.o \
	$(OS_BUILD)/matmul.o \
	$(OS_BUILD)/tokenizer.o \
	$(OS_BUILD)/transformer.o

# --- Phase 3: Pure x86-64 Mini-GPT Training & Inference Engine (32 KB ELF) ---
P3_DIR       := 03-minigpt-train
TRAIN_BUILD  := $(BUILD)/train
TRAIN_TARGET := $(BUILD)/asm-gpt-train
TRAIN_AFLAGS := -f elf64 -I$(SHARED_DIR)/ -I$(P3_DIR)/

TRAIN_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(TRAIN_BUILD)/sgemm.o \
	$(TRAIN_BUILD)/kernels.o \
	$(TRAIN_BUILD)/model.o \
	$(TRAIN_BUILD)/tui.o \
	$(TRAIN_BUILD)/main.o

# --- AArch64 NEON Port (Phase 1, native GNU-as) ---
AARCH64_AS   ?= as
AARCH64_LD   ?= ld
ARM64_BUILD  := build/arm64
ARM64_TARGET := $(BUILD)/asm-llm-aarch64

$(ARM64_BUILD):
	mkdir -p $@

$(ARM64_BUILD)/%.o: aarch64/%.S aarch64/constants.inc | $(ARM64_BUILD)
	$(AARCH64_AS) -I aarch64/ $< -o $@

arm64-smoke: $(ARM64_BUILD)/smoke.o
	$(AARCH64_LD) $< -o $(ARM64_BUILD)/smoke
	./$(ARM64_BUILD)/smoke

arm64-test-math-scalar: $(ARM64_BUILD)/test_math_scalar.o $(ARM64_BUILD)/syscalls.o $(ARM64_BUILD)/math.o
	$(AARCH64_LD) $^ -o $(ARM64_BUILD)/test_math_scalar
	python3 -c 'import struct,subprocess; v=struct.unpack("<3f",subprocess.check_output(["build/arm64/test_math_scalar"])); assert v==(0.0,1.0,2.7182817459106445),v; print("scalar math ok:",v)'

arm64-test-math: $(ARM64_BUILD)/test_math.o $(ARM64_BUILD)/syscalls.o $(ARM64_BUILD)/math.o $(ARM64_BUILD)/matmul.o
	$(AARCH64_LD) $^ -o $(BUILD)/test_math_aarch64
	python3 scripts/test_math.py $(BUILD)/test_math_aarch64

arm64-test-threads: $(ARM64_BUILD)/test_threads.o $(ARM64_BUILD)/syscalls.o $(ARM64_BUILD)/math.o $(ARM64_BUILD)/matmul.o $(ARM64_BUILD)/threads.o
	$(AARCH64_LD) $^ -o $(ARM64_BUILD)/test_threads
	python3 scripts/check_threads_aarch64.py

arm64-test-model: $(ARM64_BUILD)/test_model.o $(ARM64_BUILD)/syscalls.o $(ARM64_BUILD)/math.o $(ARM64_BUILD)/matmul.o $(ARM64_BUILD)/threads.o $(ARM64_BUILD)/tokenizer.o $(ARM64_BUILD)/transformer.o
	$(AARCH64_LD) $^ -o $(ARM64_BUILD)/test_model
	python3 scripts/check_model_aarch64.py

arm64: $(ARM64_BUILD)/main.o $(ARM64_BUILD)/syscalls.o $(ARM64_BUILD)/math.o \
       $(ARM64_BUILD)/matmul.o $(ARM64_BUILD)/threads.o $(ARM64_BUILD)/tokenizer.o \
       $(ARM64_BUILD)/transformer.o
	$(AARCH64_LD) $^ -o $(ARM64_TARGET)

arm64-check: arm64 arm64-test-math arm64-test-threads arm64-test-model
	ls -la $(ARM64_TARGET) $(BUILD)/test_math_aarch64
	file $(ARM64_TARGET)
	readelf -d $(ARM64_TARGET) || true
	wc -l aarch64/*.S aarch64/*.inc

# --- Phase 2: Bare-Metal AArch64 OS (QEMU virt) ---
OS_ARM64_BUILD  := build/os-arm64
OS_ARM64_ELF    := $(BUILD)/asm-llm-os-aarch64.elf
OS_ARM64_AFLAGS := -I aarch64/ -I 02-baremetal-os/aarch64/ --defsym BARE_METAL=1

$(OS_ARM64_BUILD):
	mkdir -p $@

$(OS_ARM64_BUILD)/%.o: aarch64/%.S aarch64/constants.inc | $(OS_ARM64_BUILD)
	$(AARCH64_AS) $(OS_ARM64_AFLAGS) $< -o $@

$(OS_ARM64_BUILD)/%.o: 02-baremetal-os/aarch64/%.S 02-baremetal-os/aarch64/os_constants.inc 02-baremetal-os/aarch64/fs_constants.inc 02-baremetal-os/aarch64/checkpoint_constants.inc aarch64/constants.inc | $(OS_ARM64_BUILD)
	$(AARCH64_AS) $(OS_ARM64_AFLAGS) $< -o $@

OS_ARM64_OBJS := \
	$(OS_ARM64_BUILD)/boot.o \
	$(OS_ARM64_BUILD)/drivers.o \
	$(OS_ARM64_BUILD)/runtime.o \
	$(OS_ARM64_BUILD)/kernel.o \
	$(OS_ARM64_BUILD)/fs.o \
	$(OS_ARM64_BUILD)/math.o \
	$(OS_ARM64_BUILD)/matmul.o \
	$(OS_ARM64_BUILD)/threads.o \
	$(OS_ARM64_BUILD)/tokenizer.o \
	$(OS_ARM64_BUILD)/transformer.o \
	$(OS_ARM64_BUILD)/checkpoint.o

$(OS_ARM64_ELF): $(OS_ARM64_OBJS) 02-baremetal-os/aarch64/linker.ld
	$(AARCH64_LD) -T 02-baremetal-os/aarch64/linker.ld $(OS_ARM64_OBJS) -o $@

os-arm64: $(OS_ARM64_ELF)

OS_ARM64_IMG    := $(BUILD)/asm-llm-os-aarch64.img

$(OS_ARM64_IMG): $(OS_ARM64_ELF)
	objcopy -O binary $(OS_ARM64_ELF) $@

os-arm64-run: $(OS_ARM64_IMG)
	qemu-system-aarch64 -M virt -cpu host -enable-kvm -m 2G -smp 4 \
		-kernel $(OS_ARM64_IMG) -initrd "$(MODEL)" \
		-append '$(CMDLINE)' -nographic

os-arm64-img: $(OS_ARM64_IMG)

# --- Phase 3: Mini-GPT Trainer AArch64 (NEON, headless) ---
TRAIN_ARM64_BUILD  := build/train-arm64
TRAIN_ARM64_TARGET := $(BUILD)/asm-gpt-train-aarch64
TRAIN_ARM64_AFLAGS := -I aarch64/ -I 03-minigpt-train/aarch64/

$(TRAIN_ARM64_BUILD):
	mkdir -p $@

$(TRAIN_ARM64_BUILD)/%.o: 03-minigpt-train/aarch64/%.S 03-minigpt-train/aarch64/train_constants.inc aarch64/constants.inc | $(TRAIN_ARM64_BUILD)
	$(AARCH64_AS) $(TRAIN_ARM64_AFLAGS) $< -o $@

TRAIN_ARM64_OBJS := \
	$(TRAIN_ARM64_BUILD)/main.o \
	$(TRAIN_ARM64_BUILD)/sgemm.o \
	$(TRAIN_ARM64_BUILD)/kernels.o \
	$(TRAIN_ARM64_BUILD)/model.o \
	$(ARM64_BUILD)/math.o \
	$(ARM64_BUILD)/syscalls.o

$(TRAIN_ARM64_TARGET): $(TRAIN_ARM64_OBJS)
	$(AARCH64_LD) $^ -o $@

train-arm64: $(TRAIN_ARM64_TARGET)

train-arm64-check: train-arm64
	python3 scripts/verify_train_ref.py --bin $(TRAIN_ARM64_TARGET) --data $(DATA) \
		--layers 2 --dim 64 --heads 2 --hidden 128 --batch 4 --seq 32 --steps 10 \
		--lr 0.001 --wd 0.1 --grad-clip 1.0 --warmup 0 --seed 42

# --- Upstream AArch64 engine (alesha-pro/llm.asm @ 55aa033, vendored 2026-12-25) ---
# Parallel native-asm engine vendored under upstream's own paths:
# 01-qwen3-inference/arm64, shared/arm64, 02-baremetal-os/arm64.
# Independent of the fork's aarch64/ NEON port above (kept as-is).
# Host toolchain: brew aarch64-elf-binutils (aarch64-elf-as/ld) + qemu-aarch64.
# Scope, evidence and gaps: docs/upstream-merge-2026-12-25.md
UP_CROSS  ?= aarch64-elf-
UP_RUNNER ?= qemu-aarch64 -cpu cortex-a72
UP_P1     := 01-qwen3-inference/arm64
UP_SHARED := shared/arm64

.PHONY: upstream-arm64 upstream-arm64-smoke upstream-arm64-math upstream-arm64-q4 upstream-arm64-prefill upstream-arm64-text upstream-arm64-threads upstream-arm64-os

upstream-arm64:
	$(MAKE) -C $(UP_P1) CROSS_COMPILE=$(UP_CROSS) RUNNER="$(UP_RUNNER)" all

upstream-arm64-smoke: upstream-arm64
	python3 -B $(UP_P1)/test_parity.py --smoke $(UP_RUNNER) $(UP_P1)/build/asm-llm

upstream-arm64-math:
	$(MAKE) -C $(UP_SHARED) CROSS_COMPILE=$(UP_CROSS) RUNNER="$(UP_RUNNER)" test

upstream-arm64-q4:
	$(MAKE) -C $(UP_P1) CROSS_COMPILE=$(UP_CROSS) RUNNER="$(UP_RUNNER)" Q4=1 all build/q4/test_logits
	python3 -B $(UP_P1)/test_q4.py --smoke $(UP_RUNNER) $(UP_P1)/build/q4/asm-llm

upstream-arm64-prefill:
	$(MAKE) -C $(UP_P1) CROSS_COMPILE=$(UP_CROSS) all build/test_logits
	$(MAKE) -C $(UP_P1) CROSS_COMPILE=$(UP_CROSS) PREFILL=1 all build/prefill/test_logits
	python3 -B $(UP_P1)/test_prefill.py $(UP_RUNNER) $(UP_P1)/build $(UP_P1)/build/prefill

upstream-arm64-text:
	$(MAKE) -C $(UP_P1) CROSS_COMPILE=$(UP_CROSS) TEXT=1 all build/text/test_logits
	python3 -B $(UP_P1)/test_text.py $(UP_RUNNER) $(UP_P1)/build/text/asm-llm

upstream-arm64-threads:
	$(MAKE) -C $(UP_P1) CROSS_COMPILE=$(UP_CROSS) THREADS=1 all build/threads/test_logits
	python3 -B $(UP_P1)/test_threads.py $(UP_RUNNER) $(UP_P1)/build/threads/asm-llm

upstream-arm64-os:
	$(MAKE) -C 02-baremetal-os/arm64 CROSS_COMPILE=$(UP_CROSS) all

.PHONY: all inference test-math check os os-check os-iso os-run train train-check check-all clean arm64 arm64-check arm64-smoke arm64-test-math-scalar arm64-test-math arm64-test-threads arm64-test-model os-arm64 os-arm64-run os-arm64-img train-arm64 train-arm64-check

all: inference $(TEST) os train

# --- Phase 1 Targets ---
inference: $(TARGET)

test-math: $(TEST)

$(BUILD):
	mkdir -p $(BUILD)

$(FAST_Q8_STAMP): | $(BUILD)
	rm -f $(BUILD)/.fast_q8_* && touch $@

$(BUILD)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/main.o: $(P1_DIR)/main.asm $(SHARED_DIR)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_math.o: $(P1_DIR)/test_math.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(TARGET): $(P1_OBJS)
	$(X86_LD) $(LDFLAGS) $(P1_OBJS) -o $@

$(TEST): $(TEST_OBJS)
	$(X86_LD) $(LDFLAGS) $(TEST_OBJS) -o $@

check: $(TARGET)
	ls -la $(TARGET)
	file $(TARGET)
	readelf -d $(TARGET) || true
	wc -l $(SHARED_DIR)/*.asm $(SHARED_DIR)/*.inc $(P1_DIR)/*.asm

# --- Phase 2 Targets ---
$(OS_BUILD):
	mkdir -p $(OS_BUILD)

$(OS_BUILD)/%.o: $(P2_DIR)/%.asm $(P2_DIR)/os_constants.inc $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/math.o: $(SHARED_DIR)/math.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/matmul.o: $(SHARED_DIR)/matmul.asm $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tokenizer.o: $(SHARED_DIR)/tokenizer.asm $(SHARED_DIR)/constants.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/transformer.o: $(SHARED_DIR)/transformer.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_ELF64): $(OS_OBJS) $(P2_DIR)/linker.ld
	$(LD) $(OS_LDFLAGS) $(OS_OBJS) -o $@

$(OS_ELF): $(OS_ELF64)
	$(OBJCOPY) -O elf32-i386 $< $@

os: $(OS_ELF)

os-check: $(OS_ELF)
	ls -la $(OS_ELF)
	file $(OS_ELF)
	readelf -S $(OS_ELF)
	readelf -l $(OS_ELF)
	readelf -d $(OS_ELF) || true
	wc -l $(P2_DIR)/*.asm $(P2_DIR)/*.inc $(P2_DIR)/linker.ld

os-iso: $(OS_ELF)
	bash scripts/mkiso.sh "$(OS_ELF)" "$(MODEL)" "$(OS_ISO)" '$(CMDLINE)'

os-run: $(OS_ELF)
	qemu-system-x86_64 -enable-kvm -cpu host -m $(RAM) -smp $(SMP) \
		-kernel $(OS_ELF) -initrd "$(MODEL)" \
		-append '$(CMDLINE)' -nographic

# --- Phase 3 Targets ---
$(TRAIN_BUILD):
	mkdir -p $(TRAIN_BUILD)

$(TRAIN_BUILD)/%.o: $(P3_DIR)/%.asm $(P3_DIR)/train_constants.inc $(SHARED_DIR)/constants.inc | $(TRAIN_BUILD)
	$(NASM) $(TRAIN_AFLAGS) $< -o $@

$(TRAIN_TARGET): $(TRAIN_OBJS)
	$(X86_LD) $(LDFLAGS) $(TRAIN_OBJS) -o $@

train: $(TRAIN_TARGET)

train-check: $(TRAIN_TARGET)
	ls -la $(TRAIN_TARGET)
	file $(TRAIN_TARGET)
	readelf -d $(TRAIN_TARGET) || true
	readelf -S $(TRAIN_TARGET)
	wc -l $(P3_DIR)/*.asm $(P3_DIR)/*.inc

check-all: check os-check train-check

clean:
	rm -rf $(BUILD)
