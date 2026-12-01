NVCC ?= nvcc
OUT_DIR ?= ../build-bm32
# Explicit target avoids the generic compute_90 fallback emitted by CUDA 12.6
# with -arch=sm_90a. Both kernels require architecture-specific WGMMA.
COMMON_FLAGS := -std=c++17 -O3 -DNDEBUG -lineinfo -I. -Iinclude
HOPPER_TARGET := -gencode=arch=compute_90a,code=sm_90a
LIBS := -lcublas -lcuda
HEADERS := $(wildcard include/*.cuh kernels/*.cuh)

.PHONY: all sweep help
all: $(OUT_DIR)/narrow_gemm

$(OUT_DIR):
	mkdir -p $@

$(OUT_DIR)/narrow_gemm: bench.cu $(HEADERS) Makefile | $(OUT_DIR)
	$(NVCC) $(COMMON_FLAGS) $(NVCCFLAGS) $(HOPPER_TARGET) $< -o $@ $(LDFLAGS) $(LIBS)

sweep: all
	python3 scripts/sweep.py --binary $(OUT_DIR)/narrow_gemm $(SWEEP_FLAGS)

help:
	@echo 'make [NVCC=/path/to/nvcc] [OUT_DIR=../build-bm32]'
	@echo 'make sweep SWEEP_FLAGS="--profile tuning --csv ../bm32-results.csv"'
	@echo 'Kernel 7: original BM=64 baseline. Kernel 8: BM=32, physical m64 WGMMA.'
