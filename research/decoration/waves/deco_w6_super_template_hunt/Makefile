NVCC ?= /usr/local/cuda/bin/nvcc
W4 = ../deco_w4_mega_diamond_vein
W5 = ../deco_w5_world_record_diamonds
CUDAFLAGS = -O3 -std=c++20 -arch=sm_120 -Xptxas=-v --fmad=false
export TMPDIR := $(CURDIR)/.build
MC = ../../../../csrc/mc_measure
OBJS = $(addprefix .build/,$(addsuffix .o,biome biomenoise biomes generator layers noise))
all: .build/pure_super_miner .build/fossil_super_miner .build/score .build/realize .build/neighbors .build/neighbors_score
.build:
	mkdir -p $@
.build/biome.o: $(W4)/biome.c | .build
	$(CC) -O3 -march=native -I$(MC) -c $< -o $@
.build/%.o: $(MC)/%.c | .build
	$(CC) -O3 -march=native -I$(MC) -c $< -o $@
.build/%_super_miner: %_super_miner.cu mine.cuh screen.cuh fast_mask.cuh $(W4)/rng.hpp $(W5)/solid_origins.cuh | .build
	$(NVCC) $(CUDAFLAGS) $< -o $@
.build/score: score.cpp $(W5)/score.cpp $(OBJS) | .build
	$(CXX) -O3 -std=c++20 -march=native -ffp-contract=off -fopenmp $< $(OBJS) -o $@
.build/realize: realize.cpp $(OBJS) | .build
	$(CXX) -O3 -std=c++20 -march=native $< $(OBJS) -o $@
SHELL = /bin/bash
.build/neighbors: neighbors.cu | .build
	$(NVCC) $(CUDAFLAGS) $< -o $@
.build/neighbors_score: $(W5)/score.cpp $(OBJS) | .build
	$(CXX) -O3 -std=c++20 -march=native -ffp-contract=off -fopenmp $< $(OBJS) -o $@
