AS      ?= as
LD      ?= ld
OBJCOPY ?= objcopy

BUILD   := build
GUEST_DIR    ?= ../05-ebpf-jev/testbed
GUEST_KERNEL ?= $(GUEST_DIR)/vmlinuz
GUEST_INITRD ?= $(GUEST_DIR)/initrd
GUEST_ROOTFS ?= $(GUEST_DIR)/root.ext4
WORKSPACE    ?= ../05-ebpf-jev

# Bootargs are the GUEST's cmdline (QEMU puts them in the DTB /chosen, which
# the surgeon hands to the guest). jev_job=boot gives an automated success
# marker; use jev_job=shell for an interactive root shell.
GUEST_APPEND ?= console=ttyAMA0 nokaslr panic=1 root=/dev/vda rw init=/jev-init \
  lsm=lockdown,capability,landlock,yama,apparmor,bpf jev_job=boot

# pauth=off: QEMU TCG traps PAC ops to EL2 even with HCR_EL2.API=1, and its
# BTI tracking conflicts with trap-and-skip emulation. With pauth=off the
# guest sees a non-PAC CPU (paciasp = NOP) and everything runs at full speed.
# -smp 2: CPU0 runs the guest, CPU1 is the surgeon's EL2 engine worker
# (onlined via PSCI CPU_ON; the guest is kept from onlining it by the DTB
# enable-method patch). The Q8 model is loaded at MODEL_PA by the loader.
MODEL ?= ../models/qwen3-0.6b-q8_0.asmbin
QEMU ?= qemu-system-aarch64 -M virt,virtualization=on -cpu max,pauth=off \
  -m 3072 -smp 2 -nographic -no-reboot -monitor none -nic none \
  -device loader,file=$(MODEL),addr=0x50000000

$(BUILD):
	mkdir -p $@

# Zero-libc Qwen3 engine (shared aarch64 port) built bare-metal into the
# surgeon; the worker CPU runs it while the guest is frozen.
ENG_DIR    := ../aarch64
ENG_AFLAGS := -I $(ENG_DIR) --defsym BARE_METAL=1
MODEL_SIZE := $(shell stat -c%s $(MODEL) 2>/dev/null || echo 0)

$(BUILD)/engine_%.o: $(ENG_DIR)/%.S $(ENG_DIR)/constants.inc | $(BUILD)
	$(AS) $(ENG_AFLAGS) $< -o $@

$(BUILD)/engine_shim.o: hv/engine_shim.S $(ENG_DIR)/constants.inc | $(BUILD)
	$(AS) $(ENG_AFLAGS) $< -o $@

ENG_OBJS := $(BUILD)/engine_math.o $(BUILD)/engine_matmul.o \
	$(BUILD)/engine_threads.o $(BUILD)/engine_tokenizer.o \
	$(BUILD)/engine_transformer.o $(BUILD)/engine_shim.o

# Track patch-word changes so boot.o rebuilds when PATCH0/PATCH1 change.
$(BUILD)/patch_defs.inc: | $(BUILD)
	@echo "PATCH0=$(PATCH0) PATCH1=$(PATCH1)" > $@.tmp
	@cmp -s $@.tmp $@ 2>/dev/null || mv $@.tmp $@
	@rm -f $@.tmp

$(BUILD)/boot.o: hv/boot.S $(ENG_DIR)/constants.inc $(BUILD)/patch_defs.inc | $(BUILD)
	$(AS) -I $(ENG_DIR) --defsym MODEL_SIZE=$(MODEL_SIZE) \
	  --defsym PATCH0=$(PATCH0) --defsym PATCH1=$(PATCH1) $< -o $@

$(BUILD)/surgeon.elf: $(BUILD)/boot.o $(ENG_OBJS) hv/linker.ld
	$(LD) -T hv/linker.ld $(BUILD)/boot.o $(ENG_OBJS) -o $@

$(BUILD)/surgeon.img: $(BUILD)/surgeon.elf
	$(OBJCOPY) -O binary $< $@

# M2/M4 watch point: resolved from runs/kallsyms.txt (make harvest) unless
# overridden. WATCH_OFF adds a byte offset to the symbol (e.g. to watch a
# specific instruction inside a function). POLICY: pass = resume into the
# trapped path, halt = freeze + wait for a UART key, patch = validate and
# apply PATCH0/PATCH1 to the watch point then resume (M4).
WATCH_SYM ?= panic
WATCH_OFF ?= 0
WATCH_VA  := $(shell v=$$(grep -w $(WATCH_SYM) runs/kallsyms.txt 2>/dev/null | head -1 | cut -d' ' -f1); [ -n "$$v" ] && python3 -c "print(hex(int('$$v',16)+$(WATCH_OFF)))")
TEXT_VA   := $(shell grep -w _text runs/kallsyms.txt 2>/dev/null | head -1 | cut -d' ' -f1)
POLICY    ?= pass
POLICY_N  := $(if $(filter halt,$(POLICY)),1,$(if $(filter patch,$(POLICY)),2,0))
# M4 patch words (default: synthesized epilogue ldp x29,x30,[sp],#16 ; ret)
PATCH0    ?= 0xA8C17BFD
PATCH1    ?= 0xD65F03C0

$(BUILD)/guest.bundle: scripts/mkbundle.py $(GUEST_KERNEL) $(GUEST_INITRD) | $(BUILD)
	python3 scripts/mkbundle.py $(GUEST_KERNEL) $(GUEST_INITRD) $@ \
	  $(if $(WATCH_VA),$(WATCH_VA) 0x$(TEXT_VA) $(POLICY_N))

surgeon: $(BUILD)/surgeon.img

bundle: $(BUILD)/guest.bundle

run: $(BUILD)/surgeon.img $(BUILD)/guest.bundle
	@mkdir -p runs
	$(QEMU) -kernel $(BUILD)/surgeon.img -initrd $(BUILD)/guest.bundle \
	  -virtfs local,path=$(WORKSPACE),mount_tag=workspace,security_model=none,id=jev \
	  -virtfs local,path=$(CURDIR)/runs,mount_tag=surgeon,security_model=none,id=surgeon \
	  -drive file=$(GUEST_ROOTFS),format=raw,if=virtio,snapshot=on \
	  -append "$(GUEST_APPEND)" 2>&1 | tee runs/m1-serial.log

# One-shot boot that writes the guest's /proc/kallsyms to runs/kallsyms.txt
# (via the second 9p share) so watch symbols can be resolved offline.
harvest: $(BUILD)/surgeon.img $(BUILD)/guest.bundle
	@mkdir -p runs
	$(QEMU) -kernel $(BUILD)/surgeon.img -initrd $(BUILD)/guest.bundle \
	  -virtfs local,path=$(WORKSPACE),mount_tag=workspace,security_model=none,id=jev \
	  -virtfs local,path=$(CURDIR)/runs,mount_tag=surgeon,security_model=none,id=surgeon \
	  -drive file=$(GUEST_ROOTFS),format=raw,if=virtio,snapshot=on \
	  -append "$(subst jev_job=boot,jev_job=kallsyms,$(GUEST_APPEND))" \
	  2>&1 | tee runs/harvest-serial.log
	@grep -E " (panic|__die|oops_enter|die)$$" runs/kallsyms.txt | head

# M2/M4: boot with the watch armed and a synthetic crash triggered by
# jev-init. WATCH_JOB=panic (default) for PASS/HALT; WATCH_JOB=survive for
# M4 PATCH (the guest reports SURVIVED_CRASH if the patch heals it).
WATCH_JOB ?= panic
run-watch: $(BUILD)/surgeon.img $(BUILD)/guest.bundle
	@mkdir -p runs
	$(QEMU) -kernel $(BUILD)/surgeon.img -initrd $(BUILD)/guest.bundle \
	  -virtfs local,path=$(WORKSPACE),mount_tag=workspace,security_model=none,id=jev \
	  -virtfs local,path=$(CURDIR)/runs,mount_tag=surgeon,security_model=none,id=surgeon \
	  -drive file=$(GUEST_ROOTFS),format=raw,if=virtio,snapshot=on \
	  -append "$(subst jev_job=boot,jev_job=$(WATCH_JOB),$(GUEST_APPEND))" \
	  2>&1 | tee runs/m2-serial.log

.PHONY: surgeon bundle run harvest run-watch
