AS ?= as
LD ?= ld
test_zcrms: engine/test_zcrms.S
	$(AS) engine/test_zcrms.S -o build/test_zcrms.o
	$(LD) build/test_zcrms.o -o build/test_zcrms
test_attn: engine/test_attn.S engine/sys.inc
	$(AS) engine/test_attn.S -o build/test_attn.o
	$(LD) build/test_attn.o -o build/test_attn