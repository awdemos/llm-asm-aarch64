AS ?= as
LD ?= ld
test_zcrms: engine/test_zcrms.S
	$(AS) engine/test_zcrms.S -o build/test_zcrms.o
	$(LD) build/test_zcrms.o -o build/test_zcrms
test_attn: engine/test_attn.S engine/sys.inc engine/kernels.inc
	$(AS) engine/test_attn.S -o build/test_attn.o
	$(LD) build/test_attn.o -o build/test_attn
test_mlp: engine/test_mlp.S engine/sys.inc engine/kernels.inc
	$(AS) engine/test_mlp.S -o build/test_mlp.o
	$(LD) build/test_mlp.o -o build/test_mlp
needle: engine/needle.S engine/sys.inc engine/kernels.inc
	$(AS) engine/needle.S -o build/needle.o
	$(LD) build/needle.o -o build/needle
needle-bare: engine/needle.S engine/boot_bare.S engine/sys_bare.inc engine/kernels.inc engine/needle.ld
	$(AS) --defsym BAREMETAL=1 engine/needle.S -o build/needle_bare.o
	$(AS) engine/boot_bare.S -o build/boot_bare.o
	$(LD) -T engine/needle.ld build/boot_bare.o build/needle_bare.o -o build/needle.elf
run-bare: needle-bare
	qemu-system-aarch64 -M virt -cpu cortex-a57 -m 1G -nographic -semihosting -kernel build/needle.elf
clean:
	rm -f build/test_zcrms build/test_attn build/test_mlp build/needle build/needle.elf build/*.o
