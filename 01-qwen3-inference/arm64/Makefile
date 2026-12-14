SHARED := ../../shared/arm64
include $(SHARED)/linux.mk

OBJECTS := main transformer attention syscalls math matmul
.PHONY: all test smoke
all: $(ARM_BUILD)/asm-llm

$(ARM_BUILD):
	mkdir -p $@

vpath %.S $(SHARED)
$(ARM_BUILD)/%.o: %.S constants.inc | $(ARM_BUILD)
	$(CROSS_COMPILE)as $(ARM_ASFLAGS) --fatal-warnings -o $@ $<

$(ARM_BUILD)/asm-llm: $(OBJECTS:%=$(ARM_BUILD)/%.o)
	$(CROSS_COMPILE)ld -static -z noexecstack -o $@ $^

$(ARM_BUILD)/test_logits: $(OBJECTS:%=$(ARM_BUILD)/%.o) $(ARM_BUILD)/test_logits.o
	$(CROSS_COMPILE)ld -static -z noexecstack --wrap=argmax_f32 -o $@ $^

test: $(ARM_BUILD)/asm-llm $(ARM_BUILD)/test_logits
	cd ../.. && python3 01-qwen3-inference/arm64/test_parity.py $(RUNNER) 01-qwen3-inference/arm64/$<

smoke: $(ARM_BUILD)/asm-llm
	cd ../.. && python3 01-qwen3-inference/arm64/test_parity.py --smoke $(RUNNER) 01-qwen3-inference/arm64/$<
