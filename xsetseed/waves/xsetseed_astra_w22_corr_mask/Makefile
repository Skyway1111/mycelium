CXX ?= c++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Wno-misleading-indentation
W18 := ../xsetseed_astra_w18_universal_lll
W19 := ../xsetseed_astra_w19_jointbridge
COMMON := ../xsetseed_astra_w12_affinesplit/audit.cpp ../xsetseed_astra_w2_invgraph/common.hpp

all: .mask .bridge .reporter .lattice

.mask: mask.cpp $(W18)/reporter.cpp $(COMMON)
	$(CXX) $(CXXFLAGS) $< -o $@

.bridge: $(W19)/bridge.cpp $(COMMON)
	$(CXX) $(CXXFLAGS) $< -o $@

.reporter: ../xsetseed_astra_w21_measure_bridge/reporter.cpp $(W18)/reporter.cpp $(COMMON)
	$(CXX) $(CXXFLAGS) $< -o $@

.lattice: $(W18)/lattice.cpp
	$(CXX) $(CXXFLAGS) $< -lgmpxx -lgmp -o $@
