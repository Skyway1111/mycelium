CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20

all: .lattice .reporter

.lattice: lattice.cpp
	$(CXX) $(CXXFLAGS) $< -lgmpxx -lgmp -o $@

.reporter: reporter.cpp ../xsetseed_astra_w12_affinesplit/audit.cpp ../xsetseed_astra_w2_invgraph/common.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

.PHONY: all
