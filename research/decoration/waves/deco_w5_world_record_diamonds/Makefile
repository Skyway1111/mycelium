.DEFAULT_GOAL := all
.PHONY: all
all: $(addprefix .build/,score corner_miner fused_hunter direct two_large near_lattice near_miner origin_batch audit_origins)
W4=../deco_w4_mega_diamond_vein
MC=../../../../csrc/mc_measure
CUDA=TMPDIR=$(CURDIR)/.build /usr/local/cuda/bin/nvcc -std=c++20 -O3 -arch=sm_120 -Xptxas=-v
CXXFLAGS=-O3 -march=native -std=c++20 -fopenmp -ffp-contract=off -Wall
OBJS=$(addprefix .build/,$(addsuffix .o,biomenoise biomes generator layers noise biome))
.build:
	mkdir -p $@
.build/%.o: $(MC)/%.c | .build
	$(CC) -O3 -march=native -I$(MC) -c $< -o $@
.build/biome.o: $(W4)/biome.c | .build
	$(CC) -O3 -march=native -I$(MC) -c $< -o $@
.build/score: score.cpp $(W4)/simulator.hpp $(W4)/rng.hpp $(OBJS)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@
.build/%: %.cu $(W4)/rng.hpp | .build
	$(CUDA) -I../deco_w1_free_chunk_lattice $< -o $@
.build/fused_hunter .build/direct .build/two_large .build/origin_batch .build/audit_origins: solid_origins.cuh
.build/direct .build/two_large .build/origin_batch .build/audit_origins: fused_hunter.cu
.build/two_large .build/near_lattice: near_lut.cuh
.build/fused_hunter .build/near_miner .build/two_large .build/near_lattice: gpu_lock.hpp
.build/fused_hunter: euclid_table.cuh
.build/corner_miner .build/origin_batch .build/direct: gpu_lock.hpp
