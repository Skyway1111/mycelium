W1=../deco_w1_free_chunk_lattice
CPPFLAGS=-I$(W1)
CXXFLAGS=-std=c++20 -Wall -Wextra -Werror -O3 -march=native -fopenmp
all: .build/legendary_miner .build/finder .build/reference
.build:
	mkdir -p $@
.build/legendary_miner: legendary_miner.cpp $(W1)/cli.hpp $(W1)/lattice.hpp | .build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@.tmp && mv $@.tmp $@
.build/finder: $(W1)/lattice_finder.cpp $(W1)/cli.hpp $(W1)/lattice.hpp | .build
	$(CXX) $(CXXFLAGS) $< -o $@.tmp && mv $@.tmp $@
.build/reference: ../../ref/worldtodecoration.cpp | .build
	$(CXX) -O2 -fwrapv $< -o $@.tmp && mv $@.tmp $@
MC=../../../../csrc/mc_measure
.build/biome_filter: biome_filter.c $(addprefix $(MC)/,biomenoise.c biomes.c generator.c layers.c noise.c) | .build
	$(CC) -O3 -march=native -fopenmp -I$(MC) $^ -lm -o $@.tmp && mv $@.tmp $@
