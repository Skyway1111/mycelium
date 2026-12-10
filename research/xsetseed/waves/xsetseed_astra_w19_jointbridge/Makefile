CXX ?= c++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra
OLD = ../xsetseed_astra_w18_universal_lll

all: .bridge .lattice

.bridge: bridge.cpp ../xsetseed_astra_w12_affinesplit/audit.cpp ../xsetseed_astra_w2_invgraph/common.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

.lattice: $(OLD)/lattice.cpp
	$(CXX) $(CXXFLAGS) $< -lgmpxx -lgmp -o $@
