NASM    := nasm
LD      := ld
OBJCOPY := objcopy

AARCH64_AS   ?= as
AARCH64_LD   ?= ld
ARM64_BUILD  := build/arm64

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

.PHONY: all inference test-math check os os-check os-iso os-run train train-check arm64-smoke arm64-test-math-scalar arm64-test-math arm64-test-threads arm64-test-model arm64 arm64-check check-all clean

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
	$(LD) $(LDFLAGS) $(P1_OBJS) -o $@

$(TEST): $(TEST_OBJS)
	$(LD) $(LDFLAGS) $(TEST_OBJS) -o $@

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
	$(LD) $(LDFLAGS) $(TRAIN_OBJS) -o $@

train: $(TRAIN_TARGET)

train-check: $(TRAIN_TARGET)
	ls -la $(TRAIN_TARGET)
	file $(TRAIN_TARGET)
	readelf -d $(TRAIN_TARGET) || true
	readelf -S $(TRAIN_TARGET)
	wc -l $(P3_DIR)/*.asm $(P3_DIR)/*.inc

# --- Native AArch64 (AArch64 NEON port) Targets ---
$(ARM64_BUILD):
	mkdir -p $(ARM64_BUILD)

$(ARM64_BUILD)/%.o: aarch64/%.S aarch64/constants.inc | $(ARM64_BUILD)
	$(AARCH64_AS) -I aarch64/ $< -o $@

arm64-smoke: $(ARM64_BUILD)/smoke.o
	$(AARCH64_LD) $< -o $(ARM64_BUILD)/smoke
	./$(ARM64_BUILD)/smoke

arm64-test-math-scalar: $(ARM64_BUILD)/test_math_scalar.o $(ARM64_BUILD)/syscalls.o $(ARM64_BUILD)/math.o
	$(AARCH64_LD) $^ -o $(ARM64_BUILD)/test_math_scalar
	python3 -c 'import math,struct,subprocess; v=struct.unpack("<3f",subprocess.check_output(["build/arm64/test_math_scalar"])); assert v[0]==0.0 and v[1]==1.0 and abs(v[2]-math.exp(1.0))<1e-6,v; print("scalar math ok:",v)'

arm64-test-math: $(ARM64_BUILD)/test_math.o $(ARM64_BUILD)/syscalls.o $(ARM64_BUILD)/math.o $(ARM64_BUILD)/matmul.o
	$(AARCH64_LD) $^ -o $(ARM64_BUILD)/test_math
	python3 scripts/test_math.py $(ARM64_BUILD)/test_math

arm64-test-threads: $(ARM64_BUILD)/test_threads.o $(ARM64_BUILD)/syscalls.o $(ARM64_BUILD)/math.o $(ARM64_BUILD)/matmul.o $(ARM64_BUILD)/threads.o
	$(AARCH64_LD) $^ -o $(ARM64_BUILD)/test_threads
	python3 scripts/check_threads_aarch64.py

arm64-test-model: $(ARM64_BUILD)/test_model.o $(ARM64_BUILD)/syscalls.o $(ARM64_BUILD)/math.o $(ARM64_BUILD)/matmul.o $(ARM64_BUILD)/threads.o $(ARM64_BUILD)/tokenizer.o $(ARM64_BUILD)/transformer.o
	$(AARCH64_LD) $^ -o $(ARM64_BUILD)/test_model
	python3 scripts/check_model_aarch64.py

arm64: $(ARM64_BUILD)/main.o $(ARM64_BUILD)/syscalls.o $(ARM64_BUILD)/math.o $(ARM64_BUILD)/matmul.o $(ARM64_BUILD)/threads.o $(ARM64_BUILD)/tokenizer.o $(ARM64_BUILD)/transformer.o
	$(AARCH64_LD) $^ -o build/asm-llm-aarch64

arm64-check: arm64 arm64-smoke arm64-test-math-scalar arm64-test-math arm64-test-threads arm64-test-model
	ls -la build/asm-llm-aarch64 $(ARM64_BUILD)/test_math
	file build/asm-llm-aarch64
	readelf -d build/asm-llm-aarch64 || true
	@lines=$$(wc -l aarch64/*.S | tail -1 | awk '{print $$1}'); \
		test "$$lines" -ge 4500 || { echo "FAIL: expected >=4500 lines of aarch64/*.S, got $$lines" >&2; exit 1; }; \
		echo "line-count sanity ok: $$lines lines in aarch64/*.S"


# --- Native AArch64 Phase 2 (Bare-Metal OS) Targets ---
# Phase 2 AArch64 port: boot.S + console.S + kernel.S (PL011, single-core, no MMU)
OS64_BUILD := $(BUILD)/os-aarch64
OS64_ELF   := $(OS64_BUILD)/asm-llm-os-aarch64.elf

$(OS64_BUILD):
	mkdir -p $(OS64_BUILD)

$(OS64_BUILD)/%.o: 02-baremetal-os/aarch64/%.S 02-baremetal-os/aarch64/linker.ld | $(OS64_BUILD)
	$(AARCH64_AS) -I 02-baremetal-os/aarch64/ $< -o $@

os-aarch64: $(OS64_BUILD)/boot.o $(OS64_BUILD)/console.o $(OS64_BUILD)/kernel.o
	$(AARCH64_LD) -T 02-baremetal-os/aarch64/linker.ld --gc-sections -s $^ -o $(OS64_ELF)

os-aarch64-run: os-aarch64
	qemu-system-aarch64 -machine virt -cpu cortex-a72 -m 2G -smp 4 -nographic -kernel $(OS64_ELF)

os-aarch64-check: os-aarch64
	ls -la $(OS64_ELF)
	file $(OS64_ELF)

check-all: check os-check os-aarch64-check train-check

clean:
	rm -rf $(BUILD)
