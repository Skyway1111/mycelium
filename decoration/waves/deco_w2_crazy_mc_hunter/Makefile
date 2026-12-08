W1 = ../deco_w1_free_chunk_lattice
CXXFLAGS = -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror
NVCC ?= /usr/local/cuda/bin/nvcc
HEADERS = $(W1)/lattice.hpp $(W1)/cli.hpp
.PHONY: cpu cuda
cpu: .build/feature_miner .build/finder .build/reference
cuda: .build/lattice_finder_v2
.build:
	mkdir -p $@
.build/feature_miner: feature_miner.cpp $(HEADERS) | .build
	$(CXX) $(CXXFLAGS) -I$(W1) $< -o $@
.build/finder: $(W1)/lattice_finder.cpp $(HEADERS) | .build
	$(CXX) $(CXXFLAGS) $< -o $@
.build/reference: ../../ref/worldtodecoration.cpp | .build
	$(CXX) -std=c++20 -O2 -fwrapv $< -o $@
.build/lattice_finder_v2: lattice_finder_v2.cu $(HEADERS) | .build
	TMPDIR=$(CURDIR)/.build $(NVCC) -std=c++20 -O3 -arch=sm_120 -Werror all-warnings -Xcompiler=-Werror --ptxas-options=-v -I$(W1) $< -o $@
