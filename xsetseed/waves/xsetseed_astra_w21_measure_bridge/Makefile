CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Wno-misleading-indentation
W18 = ../xsetseed_astra_w18_universal_lll

all: .reporter .lattice physical

.reporter: reporter.cpp $(W18)/reporter.cpp ../xsetseed_astra_w12_affinesplit/audit.cpp ../xsetseed_astra_w2_invgraph/common.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

.lattice: $(W18)/lattice.cpp
	$(CXX) $(CXXFLAGS) $< -lgmpxx -lgmp -o $@

physical: ../xsetseed_astra_w20_universal_stride/physical.cpp ../xsetseed_astra_w19_rectjoin/join.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
