include linux.mk

.PHONY: all test
all: $(ARM_BUILD)/test_math

$(ARM_BUILD):
	mkdir -p $@

$(ARM_BUILD)/%.o: %.S | $(ARM_BUILD)
	$(CROSS_COMPILE)as $(ARM_ASFLAGS) --fatal-warnings -o $@ $<

$(ARM_BUILD)/test_math: $(ARM_BUILD)/test_math.o $(ARM_BUILD)/math.o $(ARM_BUILD)/matmul.o
	$(CROSS_COMPILE)ld -static -z noexecstack -o $@ $^

test: $(ARM_BUILD)/test_math
	# MERGE 2026-12-25: runner-aware variant vendored as test_math_runner.py
	# (the fork's scripts/test_math.py has a different, binary-only CLI).
	python3 ../../scripts/test_math_runner.py $(RUNNER) $<
	python3 test_edges.py $(RUNNER) $<
