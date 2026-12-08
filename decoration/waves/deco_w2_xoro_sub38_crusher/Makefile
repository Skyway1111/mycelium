CXX ?= g++
STD = -std=c++20 -march=native
PY = python3 -B

all: xoro2_solver packed_solver conditional conditional_packed

full.model packed.model full.offset packed.offset &: circuit.py
	$(PY) circuit.py

full.order.coords: full.order coordinates.py circuit.py
	$(PY) coordinates.py full full.order

packed.order.coords: packed.order coordinates.py circuit.py
	$(PY) coordinates.py packed packed.order

packed-static.set.coords: packed-static.set coordinates.py circuit.py
	$(PY) coordinates.py packed packed-static.set

full.inc: compile.py circuit.py full.order
	$(PY) compile.py full full.order --look 3

packed.inc: compile.py circuit.py packed.order
	$(PY) compile.py packed packed.order --look 1

xoro2_solver: xoro2_solver.cpp full.inc native.hpp slice.hpp
	$(CXX) -O2 $(STD) -DSIMD_LOG=3 $< -o $@

packed_solver: xoro2_solver.cpp packed.inc native.hpp slice.hpp
	$(CXX) -O2 $(STD) -DSIMD_LOG=2 -DPACKED $< -o $@

conditional: conditional.cpp native.hpp full.model full.offset full.order.coords
	$(CXX) -O3 $(STD) $< -o $@

conditional_packed: conditional.cpp native.hpp packed.model packed.offset packed.order.coords
	$(CXX) -O3 $(STD) -DPACKED $< -o $@

search: search.cpp full.model
	$(CXX) -O3 $(STD) $< -o $@

packed_search: search.cpp packed.model
	$(CXX) -O3 $(STD) -DPACKED $< -o $@

check: all packed-static.set.coords
	./xoro2_solver check 512 611301
	./packed_solver check 512 611301
	./conditional_packed packed-static.set check 256 0 583760 > /dev/null
	$(PY) verify.py

.PHONY: all check
