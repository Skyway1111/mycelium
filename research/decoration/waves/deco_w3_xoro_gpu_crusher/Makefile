NVCC ?= /usr/local/cuda/bin/nvcc
OBJCOPY ?= objcopy
CUDAFLAGS = -frandom-seed=5080 -std=c++20 -O3 -arch=sm_120 -Xptxas=-v
W2 = ../deco_w2_xoro_sub38_crusher
REF = ../../ref/from2nextlongs.cu
GEN = generate.py circuit_gpu.py native_circuit.py extra.py learn.py propagate.py rewrite.py

all: xoro2_gpu reference collector cpu_solver

xoro2_gpu: xoro2_gpu.cu gpu.inc
	$(NVCC) $(CUDAFLAGS) $< -o $@
	$(OBJCOPY) --strip-debug $@

gpu.inc: $(GEN) $(W2)/full.inc $(W2)/full.order $(W2)/circuit.py
	python3 -B generate.py

reference: $(REF)
	$(NVCC) -O3 -arch=sm_120 -Xptxas=-v $< -o $@

collector: collector.cu
	$(NVCC) -O3 -arch=sm_120 -Xptxas=-v $< -o $@

collector.cu: collector.py $(REF)
	python3 -B collector.py

cpu_solver: $(W2)/xoro2_solver.cpp $(W2)/full.inc $(W2)/native.hpp $(W2)/slice.hpp
	$(CXX) -O2 -std=c++20 -march=native -DSIMD_LOG=3 $< -o $@

validate: validate.cpp gpu.inc
	$(CXX) -std=c++20 -O1 $< -o $@

check: validate
	./validate

.PHONY: all check

scratch/frontier/gpu.inc: $(GEN) $(W2)/full.inc $(W2)/full.order $(W2)/circuit.py
	mkdir -p scratch/frontier
	python3 -B generate.py --full-frontier --output $@

scratch/frontier/xoro2_gpu: xoro2_gpu.cu scratch/frontier/gpu.inc
	cp $< scratch/frontier/xoro2_gpu.cu
	$(NVCC) $(CUDAFLAGS) scratch/frontier/xoro2_gpu.cu -o $@
	$(OBJCOPY) --strip-debug $@

full-frontier: scratch/frontier/xoro2_gpu
.PHONY: full-frontier
