CXXFLAGS=-O3 -march=native -std=c++20 -fopenmp -ffp-contract=off -Wall
MC=../../../../csrc/mc_measure
OBJS=$(addprefix .build/,$(addsuffix .o,biomenoise biomes generator layers noise biome))
all: .build/score .build/oracle .build/biome_filter .build/diamond_miner
.build:
	mkdir -p $@
.build/%.o: $(MC)/%.c | .build
	$(CC) -O3 -march=native -I$(MC) -c $< -o $@
.build/biome.o: biome.c | .build
	$(CC) -O3 -march=native -I$(MC) -c $< -o $@
.build/biome_filter: biome_filter.cpp rng.hpp $(OBJS)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -lm -o $@
.build/score: score.cpp simulator.hpp rng.hpp | .build
	$(CXX) $(CXXFLAGS) $< -o $@
.build/oracle: oracle.cpp simulator.hpp rng.hpp | .build
	$(CXX) $(CXXFLAGS) $< -o $@
.build/diamond_miner: diamond_miner.cu rng.hpp | .build
	TMPDIR=$(CURDIR)/.build /usr/local/cuda/bin/nvcc -std=c++20 -O3 -arch=sm_120 -Xptxas=-v $< -o $@
