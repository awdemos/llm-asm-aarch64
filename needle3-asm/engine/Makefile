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
