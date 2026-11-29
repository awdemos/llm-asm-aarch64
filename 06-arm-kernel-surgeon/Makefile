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

$(BUILD)/guest.bundle: scripts/mkbundle.py $(GUEST_KERNEL) $(GUEST_INITRD) | $(BUILD)
	python3 scripts/mkbundle.py $(GUEST_KERNEL) $(GUEST_INITRD) $@

surgeon: $(BUILD)/surgeon.img

bundle: $(BUILD)/guest.bundle

run: $(BUILD)/surgeon.img $(BUILD)/guest.bundle
	@mkdir -p runs
	$(QEMU) -kernel $(BUILD)/surgeon.img -initrd $(BUILD)/guest.bundle \
	  -virtfs local,path=$(WORKSPACE),mount_tag=workspace,security_model=none,id=jev \
	  -drive file=$(GUEST_ROOTFS),format=raw,if=virtio,snapshot=on \
	  -append "$(GUEST_APPEND)" 2>&1 | tee runs/m1-serial.log

.PHONY: surgeon bundle run
