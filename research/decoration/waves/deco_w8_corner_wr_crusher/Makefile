NVCC ?= /usr/local/cuda/bin/nvcc
CUDAFLAGS = -O3 -std=c++20 -arch=sm_120 -Xptxas=-v --fmad=false
W6 = ../deco_w6_super_template_hunt
MC_OBJS = $(W6)/.build/biome.o $(W6)/.build/biomenoise.o $(W6)/.build/biomes.o $(W6)/.build/generator.o $(W6)/.build/layers.o $(W6)/.build/noise.o

all: .build/corner_miner .build/corner_sweep .build/corner_score .build/debris_wr

.build:
	mkdir -p $@

.build/corner_miner: corner_miner.cu | .build
	$(NVCC) $(CUDAFLAGS) $< -o $@

.build/corner_sweep: corner_sweep.cu | .build
	$(NVCC) $(CUDAFLAGS) $< -o $@

.build/corner_score: corner_score.cpp $(MC_OBJS) | .build
	$(CXX) -O3 -std=c++20 -march=native -ffp-contract=off -fopenmp $< $(MC_OBJS) -o $@

.build/debris_wr: debris_wr.cu | .build
	$(NVCC) $(CUDAFLAGS) $< -o $@
