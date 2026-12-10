CC        ?= gcc
CXX       ?= g++
NVCC      ?= $(shell command -v nvcc || echo /usr/local/cuda/bin/nvcc)
CUDA_ARCH ?= sm_120
MC        := ../../csrc/mc_measure

CFLAGS    := -O3 -march=native -fno-fast-math -std=gnu11 -fwrapv -I$(MC)
CXXFLAGS  := -O3 -march=native -std=c++17 -fopenmp -I$(MC)
NVCCFLAGS := -O3 -arch=$(CUDA_ARCH) -std=c++17

MC_SRCS   := $(MC)/biomenoise.c $(MC)/biomes.c $(MC)/generator.c $(MC)/layers.c $(MC)/noise.c $(MC)/terrainnoise.c
MC_OBJS   := $(patsubst $(MC)/%.c,.mc_%.o,$(MC_SRCS))

CPU_BINS  := dump_world crlb_test biome_box_test blind_xz lifter
GPU_BINS  := blind_xz_gpu verify_gpu

.PHONY: all cpu gpu clean

all: cpu gpu
cpu: $(CPU_BINS)
gpu: $(GPU_BINS)

.mc_%.o: $(MC)/%.c
	$(CC) $(CFLAGS) -Wno-unused-function -Wno-unused-variable -c $< -o $@

libmc.a: $(MC_OBJS)
	ar rcs $@ $^

dump_world: dump_world.c libmc.a
	$(CC) $(CFLAGS) $< libmc.a -lm -o $@

crlb_test: crlb_test.c libmc.a
	$(CC) $(CFLAGS) $< libmc.a -lm -o $@

biome_box_test: biome_box_test.cpp
	$(CXX) $(CXXFLAGS) $< -lm -o $@

blind_xz: blind_xz.cpp
	$(CXX) $(CXXFLAGS) $< -lm -o $@

lifter: lifter.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

blind_xz_gpu: blind_xz_gpu.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

verify_gpu: verify_gpu.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	rm -f $(CPU_BINS) $(GPU_BINS) libmc.a .mc_*.o
