# Makefile for CPU C and CUDA OMP/MMV implementations
# Project layout:
#   C_implementation/      -> CPU .c files and CPU common header(s)
#   Cuda_implementation/   -> CUDA .cu files and CUDA common header(s)
#   benchmarks/            -> Python ctypes benchmark scripts
#   build/                 -> generated shared libraries (.so)
#
# Typical commands:
#   make              # build CPU + CUDA shared libraries into ./build
#   make cpu          # build only CPU C shared libraries
#   make cuda         # build only CUDA shared libraries
#   make hybrid       # build only the sliding-window hybrid CUDA shared library
#   make list         # show sources and outputs
#   make clean
#
# Python ctypes example from a script inside benchmarks/:
#   lib = ctypes.CDLL("../build/libOMPMMV.so")
#   lib = ctypes.CDLL("../build/libOMPMMV_cuda.so")

SHELL := /bin/bash

# -----------------------------------------------------------------------------
# Compilers
# -----------------------------------------------------------------------------
CC   ?= gcc
NVCC ?= nvcc

# -----------------------------------------------------------------------------
# Directories
# -----------------------------------------------------------------------------
C_IMPL_DIR    ?= C_implementation
CUDA_IMPL_DIR ?= Cuda_implementation
BENCH_DIR     ?= benchmarks
BUILD_DIR     ?= build

# -----------------------------------------------------------------------------
# CPU C sources
# -----------------------------------------------------------------------------
C_SOURCES := \
	OMP_naive.c \
	OMP_QR.c \
	OMPMMV.c \
	OMPMMV_QR.c \
	OMMP.c \
	OMMP_QR.c \
	OMMPMMV.c \
	OMMPMMV_QR.c

C_SRCS := $(foreach f,$(C_SOURCES),$(C_IMPL_DIR)/$(f))
C_LIBS := $(foreach f,$(basename $(C_SOURCES)),$(BUILD_DIR)/lib$(notdir $(f)).so)

# -----------------------------------------------------------------------------
# CUDA sources
# -----------------------------------------------------------------------------
CUDA_SOURCES := \
	naive_OMP_cuda.cu \
	OMP_QR_cuda.cu \
	OMPMMV_cuda.cu \
	OMPMMV_QR_cuda.cu \
	OMMP_cuda.cu \
	OMMP_QR_cuda.cu \
	OMMPMMV_cuda.cu \
	OMMPMMV_QR_cuda.cu \
	sliding_windows_hybrid.cu

CUDA_SRCS := $(foreach f,$(CUDA_SOURCES),$(CUDA_IMPL_DIR)/$(f))
CUDA_LIBS := $(foreach f,$(basename $(CUDA_SOURCES)),$(BUILD_DIR)/lib$(notdir $(f)).so)

# -----------------------------------------------------------------------------
# Headers / includes
# -----------------------------------------------------------------------------
CPU_COMMON_HEADER  := $(C_IMPL_DIR)/omp_mmv_common.h
CUDA_COMMON_HEADER := $(CUDA_IMPL_DIR)/omp_mmv_cuda_common.cuh

COMMON_INCLUDES := -I$(C_IMPL_DIR) -I$(CUDA_IMPL_DIR)

# -----------------------------------------------------------------------------
# Flags
# -----------------------------------------------------------------------------
CFLAGS  ?= -O3 -std=c11 -fPIC -Wall -Wextra -fopenmp
LDFLAGS ?= -shared -fopenmp

# LAPACKE/OpenBLAS are needed by least-squares CPU variants.
CPU_LIBS_LINK ?= -llapacke -lopenblas -lm

# CUDA shared libraries for ctypes.
NVCCFLAGS ?= -O3 -shared -Xcompiler="-fPIC" -Xcompiler="-Wall" -Xcompiler="-Wextra"
CUDA_LIBS_LINK ?= -lcublas -lcusolver -lcudart

# Example for GTX 1080 Ti:
#   make cuda CUDA_ARCH="-gencode arch=compute_61,code=sm_61"
CUDA_ARCH ?=

# -----------------------------------------------------------------------------
# Targets
# -----------------------------------------------------------------------------
.PHONY: all cpu cuda hybrid dirs clean list check-c-sources check-cuda-sources check-layout

all: cpu cuda

cpu: dirs check-c-sources $(C_LIBS)

cuda: dirs check-cuda-sources $(CUDA_LIBS)

dirs:
	@mkdir -p $(BUILD_DIR)

check-layout:
	@test -d $(C_IMPL_DIR) || (echo "Missing directory: $(C_IMPL_DIR)" && exit 1)
	@test -d $(CUDA_IMPL_DIR) || (echo "Missing directory: $(CUDA_IMPL_DIR)" && exit 1)
	@test -d $(BENCH_DIR) || echo "Warning: benchmark directory not found: $(BENCH_DIR)"

# -----------------------------------------------------------------------------
# Build rules
# -----------------------------------------------------------------------------
# CPU C -> shared object in build/
$(BUILD_DIR)/lib%.so: $(C_IMPL_DIR)/%.c $(CPU_COMMON_HEADER) | dirs
	$(CC) $(CFLAGS) $(COMMON_INCLUDES) $(LDFLAGS) -o $@ $< $(CPU_LIBS_LINK)

# CUDA .cu -> shared object in build/
$(BUILD_DIR)/lib%.so: $(CUDA_IMPL_DIR)/%.cu $(CUDA_COMMON_HEADER) | dirs
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(COMMON_INCLUDES) -o $@ $< $(CUDA_LIBS_LINK)

# Hybrid sliding-window CUDA implementation
$(BUILD_DIR)/libsliding_windows.so: $(CUDA_IMPL_DIR)/sliding_windows.cu | dirs
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(COMMON_INCLUDES) -o $@ $< $(CUDA_LIBS_LINK)

# -----------------------------------------------------------------------------
# Source validation
# -----------------------------------------------------------------------------
check-c-sources: check-layout
	@missing=0; \
	for f in $(C_SRCS); do \
		if [[ ! -f $$f ]]; then echo "Missing C source: $$f"; missing=1; fi; \
	done; \
	if [[ ! -f $(CPU_COMMON_HEADER) ]]; then echo "Missing CPU header: $(CPU_COMMON_HEADER)"; missing=1; fi; \
	if [[ $$missing -ne 0 ]]; then exit 1; fi

check-cuda-sources: check-layout
	@missing=0; \
	for f in $(CUDA_SRCS); do \
		if [[ ! -f $$f ]]; then echo "Missing CUDA source: $$f"; missing=1; fi; \
	done; \
	if [[ ! -f $(CUDA_COMMON_HEADER) ]]; then echo "Missing CUDA header: $(CUDA_COMMON_HEADER)"; missing=1; fi; \
	if [[ $$missing -ne 0 ]]; then exit 1; fi

# -----------------------------------------------------------------------------
# Utility targets
# -----------------------------------------------------------------------------
list:
	@echo "CPU C sources -> build outputs:"; \
	for f in $(C_SRCS); do echo "  $$f -> $(BUILD_DIR)/lib$$(basename $$f .c).so"; done
	@echo ""; echo "CUDA sources -> build outputs:"; \
	for f in $(CUDA_SRCS); do echo "  $$f -> $(BUILD_DIR)/lib$$(basename $$f .cu).so"; done
	@echo ""; echo "Benchmark directory: $(BENCH_DIR)"

clean:
	@rm -rf $(BUILD_DIR)
	@echo "Cleaned $(BUILD_DIR)."