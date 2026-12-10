NVCC ?= /usr/local/cuda/bin/nvcc
W4 = ../deco_w4_mega_diamond_vein
W5 = ../deco_w5_world_record_diamonds
MC = ../../../../csrc/mc_measure
export TMPDIR := $(CURDIR)/.build
OBJS = $(addprefix .build/,$(addsuffix .o,biome biomenoise biomes generator layers noise))
all: .build/sweep .build/score
.build:
	mkdir -p $@
.build/biome.o: $(W4)/biome.c | .build
	$(CC) -O3 -march=native -I$(MC) -c $< -o $@
.build/%.o: $(MC)/%.c | .build
	$(CC) -O3 -march=native -I$(MC) -c $< -o $@
.build/score: score.cpp $(OBJS) $(W5)/score.cpp $(W4)/simulator.hpp | .build
	$(CXX) -O3 -std=c++20 -ffp-contract=off -march=native -fopenmp $< $(OBJS) -o $@
.build/sweep: sweep_55face.cu $(W4)/rng.hpp ../deco_w1_free_chunk_lattice/lattice.hpp | .build
	$(NVCC) -O3 -std=c++20 -arch=sm_120 -Xptxas=-v $< -o $@
