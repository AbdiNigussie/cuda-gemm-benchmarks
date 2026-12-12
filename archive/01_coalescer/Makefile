VERILATOR ?= verilator
JOBS ?= 3
build1/Vcoalescer: coalescer.sv sim.cpp
	$(VERILATOR) --cc --exe --build -j $(JOBS) -Wall --trace --top-module coalescer -GREFILL=1 --Mdir build1 coalescer.sv sim.cpp
.PHONY: clean
clean:
	rm -rf build1
