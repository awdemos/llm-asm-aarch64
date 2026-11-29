AS ?= as
LD ?= ld
test_zcrms: engine/test_zcrms.S
	$(AS) engine/test_zcrms.S -o build/test_zcrms.o
	$(LD) build/test_zcrms.o -o build/test_zcrms
