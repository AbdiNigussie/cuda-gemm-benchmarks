NVCC ?= nvcc
ARCH ?= sm_89
.PHONY: model run clean replay
gemm: gemm.cu kernels.cuh
	$(NVCC) -std=c++17 -O3 -lineinfo -arch=$(ARCH) -Xptxas=-v gemm.cu -o gemm -lcublas
model:
	python3 model.py
	python3 scaling.py
.PHONY: hardware repeat
hardware:
	python3 hardware.py
repeat: hardware
	python3 repeat.py
replay: model
	$(MAKE) -C archive/01_coalescer build1/Vcoalescer
	archive/01_coalescer/build1/Vcoalescer 1 replay traces.txt >results/replay.csv
	python3 model.py --check
run: gemm
	@mkdir -p results
	./gemm >results/timing.tmp 2>results/device.txt || { cat results/device.txt; exit 1; }
	python3 summarize.py results/timing.tmp
	mv results/timing.tmp results/timing.csv
clean:
	rm -f gemm host_test traces.txt
	$(MAKE) -C archive/01_coalescer clean
.PHONY: host
host_test: host_test.cpp kernels.cuh
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Wno-unknown-pragmas -fopenmp host_test.cpp -o host_test
host: host_test model
	OMP_WAIT_POLICY=PASSIVE OMP_STACKSIZE=512K ./host_test >results/host.csv
	python3 model.py --host

.PHONY: regression full evidence plots reproduce
regression: replay host
full: regression
	$(MAKE) plots evidence
evidence:
	python3 tools/audit.py
plots:
	python3 tools/plot.py
	python3 tools/plot.py gpu
reproduce:
	python3 tools/reproduce.py
