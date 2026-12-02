NVCC ?= nvcc
OUT_DIR ?= ../build-bm32
# Explicit target avoids the generic compute_90 fallback emitted by CUDA 12.6
# with -arch=sm_90a. These kernels require architecture-specific WGMMA.
COMMON_FLAGS := -std=c++17 -O3 -DNDEBUG -lineinfo -I. -Iinclude
HOPPER_TARGET := -gencode=arch=compute_90a,code=sm_90a
LIBS := -lcublas -lcuda
HEADERS := $(wildcard include/*.cuh include/*.h kernels/*.cuh)
SIZES := 64x1024x1024 64x2048x2048 64x4096x4096
SIZE_BINARIES := $(addprefix $(OUT_DIR)/narrow_gemm_,$(SIZES))

.PHONY: all sweep help
all: $(OUT_DIR)/narrow_gemm $(SIZE_BINARIES)

$(OUT_DIR):
	mkdir -p $@

$(OUT_DIR)/narrow_gemm: bench.cu $(HEADERS) Makefile | $(OUT_DIR)
	$(NVCC) $(COMMON_FLAGS) $(NVCCFLAGS) $(HOPPER_TARGET) $< -o $@ $(LDFLAGS) $(LIBS)

define SHAPE_BINARY
$(OUT_DIR)/narrow_gemm_$(1): bench.cu $(HEADERS) Makefile | $(OUT_DIR)
	$$(NVCC) $$(COMMON_FLAGS) $$(NVCCFLAGS) -DNARROW_N=$(word 2,$(subst x, ,$(1))) -DNARROW_K=$(word 3,$(subst x, ,$(1))) $$(HOPPER_TARGET) $$< -o $$@ $$(LDFLAGS) $$(LIBS)
endef
$(foreach shape,$(SIZES),$(eval $(call SHAPE_BINARY,$(shape))))

sweep: all
	python3 scripts/sweep.py --binary $(OUT_DIR)/narrow_gemm $(SWEEP_FLAGS)

help:
	@echo 'make [NVCC=/path/to/nvcc] [OUT_DIR=../build-bm32]'
	@echo 'make sweep SWEEP_FLAGS="--profile tuning --csv ../bm32-results.csv"'
	@echo 'Kernel 7: original BM=64 baseline. Kernel 8: BM=32, physical m64 WGMMA.'
	@echo 'Kernel 9: BM32 workspace with alternating forward/backward workers.'
	@echo 'Builds shape binaries for 64x1024x1024, 64x2048x2048, 64x4096x4096, plus the original 64x4096x8192.'
	@echo 'Benchmark and sweep default to cold-cache timing; pass --cache warm for a warm-cache comparison.'
