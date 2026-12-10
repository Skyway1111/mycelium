CXX ?= g++
NVCC := $(or $(shell command -v nvcc),/usr/local/cuda/bin/nvcc)
ARCH ?= native
GPU_ARCH ?= sm_120
CPU_FLAGS = -std=c++20 -O3 -march=$(ARCH) -fopenmp -Wall -Wextra -Werror
HEADERS = cli.hpp lattice.hpp

.PHONY: cpu cuda verify
cpu: .build/lattice_finder
cuda: .build/lattice_finder_cuda
verify: cpu .build/verify .build/reference
	.build/verify
	python3 verify_cli.py

.build:
	mkdir -p $@
.build/lattice_finder: lattice_finder.cpp $(HEADERS) | .build
	$(CXX) $(CPU_FLAGS) $< -o $@
.build/lattice_finder_cuda: lattice_finder.cu $(HEADERS) | .build
	TMPDIR=$(CURDIR)/.build $(NVCC) -std=c++20 -O3 -arch=$(GPU_ARCH) -Werror all-warnings $< -o $@
.build/verify: verify.cpp lattice.hpp | .build
	$(CXX) $(CPU_FLAGS) -fsanitize=undefined -fsanitize-undefined-trap-on-error $< -o $@
.build/reference: ../../ref/worldtodecoration.cpp | .build
	$(CXX) -std=c++20 -O2 -fwrapv $< -o $@
