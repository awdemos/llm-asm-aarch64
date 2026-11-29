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
QEMU ?= qemu-system-aarch64 -M virt,virtualization=on -cpu max,pauth=off \
  -m 3072 -smp 1 -nographic -no-reboot -monitor none -nic none

$(BUILD):
	mkdir -p $@

$(BUILD)/boot.o: hv/boot.S | $(BUILD)
	$(AS) $< -o $@

$(BUILD)/surgeon.elf: $(BUILD)/boot.o hv/linker.ld
	$(LD) -T hv/linker.ld $(BUILD)/boot.o -o $@

$(BUILD)/surgeon.img: $(BUILD)/surgeon.elf
	$(OBJCOPY) -O binary $< $@

# M2 watch point: resolved from runs/kallsyms.txt (make harvest) unless
# overridden. POLICY: pass = restore+resume into the trapped path,
# halt = freeze the guest and wait for a UART key before PASS.
WATCH_SYM ?= panic
WATCH_VA  := $(shell grep -w $(WATCH_SYM) runs/kallsyms.txt 2>/dev/null | head -1 | cut -d' ' -f1)
TEXT_VA   := $(shell grep -w _text runs/kallsyms.txt 2>/dev/null | head -1 | cut -d' ' -f1)
POLICY    ?= pass
POLICY_N  := $(if $(filter halt,$(POLICY)),1,0)

$(BUILD)/guest.bundle: scripts/mkbundle.py $(GUEST_KERNEL) $(GUEST_INITRD) | $(BUILD)
	python3 scripts/mkbundle.py $(GUEST_KERNEL) $(GUEST_INITRD) $@ \
	  $(if $(WATCH_VA),0x$(WATCH_VA) 0x$(TEXT_VA) $(POLICY_N))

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

# M2: boot with the watch armed and a synthetic panic() triggered by
# jev-init (sysrq crash). POLICY=pass (default) resumes into the panic;
# POLICY=halt freezes the guest until a key is pressed on the console.
run-watch: $(BUILD)/surgeon.img $(BUILD)/guest.bundle
	@mkdir -p runs
	$(QEMU) -kernel $(BUILD)/surgeon.img -initrd $(BUILD)/guest.bundle \
	  -virtfs local,path=$(WORKSPACE),mount_tag=workspace,security_model=none,id=jev \
	  -virtfs local,path=$(CURDIR)/runs,mount_tag=surgeon,security_model=none,id=surgeon \
	  -drive file=$(GUEST_ROOTFS),format=raw,if=virtio,snapshot=on \
	  -append "$(subst jev_job=boot,jev_job=panic,$(GUEST_APPEND))" \
	  2>&1 | tee runs/m2-serial.log

.PHONY: surgeon bundle run harvest run-watch
