# FP32 GEMM from lane mapping to device time

At 1024 × 1024 × 1024, assigning two output rows to each thread cut median kernel time from 1.822 to 1.092 ms in the primary RTX 4060 Laptop run. Pedantic cuBLAS still led at 0.265 ms. The smaller problems show why requested sectors alone cannot predict execution time.

![Measured CUDA event times](results/timing.svg)

## Reproduce

Use Python 3.10 or newer with assertions enabled. Run `python3 tools/audit.py` to check the saved evidence using the standard library. To rebuild in a clean temporary directory, start at this repository's root on Linux or WSL with Git, GNU Make and g++ with OpenMP. Ubuntu 24.04 with Python 3.12 and the pinned packages was used for the reference runs.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
export VERILATOR=$(command -v verilator-cli)
make reproduce
```

The [RTL replay harness](archive/01_coalescer) is included here. Host emulation needs 256 OpenMP threads. The GPU runner is optional.

Use `make regression` for the shorter suite. `make full` rebuilds results in this checkout. Individual commands are listed below.

```sh
make model replay host
python3 hardware.py --validate        # audit existing samples without GPU
python3 hardware.py --validate-repeats  # check all 2,250 batches and their summary
make hardware                         # live rebuild, smoke, timing, optional profiling, chart
python3 repeat.py                     # two extra processes using the same executable
./gemm --profile blocked 256 256 256  # one checked launch
```

Use a CUDA system with nvcc, cuBLAS, nvidia-smi, CUDA headers and a compatible driver. The hardware runner inspects physical device 0, forces a rebuild and replaces current results. Use a fresh copy for another machine. `make repeat` runs hardware then two repeats. Raw files in [repeats](results/repeats) belong to the recorded primary run and should be regenerated together when comparing new measurements. The original four-way run is [archived separately](archive/local-baseline/timing.csv).

After a new single hardware run, the root evidence audit will flag a mismatch with the previous repeat summary. Run `python3 repeat.py` in that checkout to finish the new set.

## Design

```text
Row-major A[M,K], B[K,N] → 32 × 8 thread block
 ├─ strided     x changes i    A stride K, B broadcast
 ├─ coalesced   x changes j    A broadcast, B adjacent
 ├─ tiled       8 × 32 outputs,  K step 32, shared A and B
 └─ blocked    16 × 32 outputs,  K step 32, two accumulators per thread
                     ↓
                 C[M,N] ↔ CPU double reference and Cᵀ = Bᵀ Aᵀ via cuBLAS
```

[kernels.cuh](kernels.cuh) preserves the three supplied kernels. For each 32-deep tile, the old shared kernel loads 8 × 32 A words and 32 × 32 B words for 256 outputs. B dominates the input footprint. The new kernel shares those same B words across 512 outputs and doubles the A rows. Threads outside M or N still reach both barriers. The two accumulators are an optimization hypothesis about reuse and parallelism. [Compiler output](results/compile.txt) shows 5,120 versus 6,144 shared bytes per block and 40 registers per thread for both builds. Performance counter attribution remains open.

## Worked example and three checks

For a 32³ problem the direct mappings each have 32 warps × 32 steps × 2 input instructions = 2,048 requests. A strided warp needs 32 A sectors and one B sector per step. A contiguous warp needs one A sector and four B sectors. Tiling with 8 rows needs four blocks × 40 loads × four sectors. Blocking with 16 rows needs two blocks × 48 loads × four sectors.

| Layout | Source requests | Requested 32-byte sectors |
|---|---:|---:|
| Strided | 2,048 | 33,792 |
| Coalesced | 2,048 | 5,120 |
| Tiled | 160 | 640 |
| Blocked | 96 | 384 |

![Modeled load sectors](results/sectors.svg)

1. [model.py](model.py) enumerates aligned synthetic addresses, active masks and distinct sectors per source input load. [scaling.py](scaling.py) independently computes interval counts, including unaligned rows and matrix tails. Both agree on all [44 model rows](results/model.csv).
2. The original REFILL simulator replays all nonempty requests. Its [CSV](results/replay.csv) agrees with modeled sectors and one cycle plus emitted beats. These are coalescer cycles.
3. [Host execution](results/host.csv) runs the same kernel bodies in OpenMP with 256 workers, exact dyadic data, a scalar double oracle, bounds checks, NaN initialization and output guards. An independent source-site check derives reduction index or row/tile from observed indices before grouping equal per-operand ordinals. Prefix-only predication permits grouping here. A missing interior load in a future kernel could invalidate it.

The original nine rows are retained among 11 shapes × four kernels. Cases include 1, 31, 32, 33, skinny matrices and partial K tiles through 129. The host accepts K up to 160 and explicitly exercises rejection at 161. Device correctness includes nine small shapes × five implementations, decimal and dyadic inputs, all outputs checked and 128 guard bytes on each side of C. It uses zero tolerance for exact tests and absolute error ≤ 0.0002 + 0.00003 × |reference| otherwise. See [small.txt](results/small.txt).

## Timing method and results

[gemm.cu](gemm.cu) uses row-major FP32, explicit fused multiply-add in the custom kernels, and cublasSgemm with CUBLAS_PEDANTIC_MATH and reversed operands/dimensions. Each shape shares data from MT19937 seed 2027, alpha 1 and beta 0. Every implementation passes its accuracy check before any timed batch for the shape. Five warmups per implementation precede 25 rounds with rotating order. One CUDA event interval surrounds ten default-stream launches, divided by ten. These hot-buffer measurements exclude allocation, transfer, host reference, warmup and checking. Report sorted samples 3, 13 and 23 for p10, median and p90. Throughput in GFLOP/s is 2MNK divided by median milliseconds and 10⁶.

| M × N × K | Tiled ms | Blocked ms | Tiled / blocked | cuBLAS ms |
|---|---:|---:|---:|---:|
| 37 × 65 × 29 | 0.007168 | 0.005645 | 1.270 | 0.019450 |
| 63 × 67 × 71 | 0.005530 | 0.006451 | 0.857 | 0.018506 |
| 256³ | 0.03820 | 0.03533 | 1.081 | 0.03328 |
| 128 × 1024 × 256 | 0.06339 | 0.03983 | 1.591 | 0.03501 |
| 512³ | 0.23562 | 0.14539 | 1.621 | 0.04841 |
| 1024³ | 1.82200 | 1.09168 | 1.669 | 0.26460 |

The [primary samples](results/samples.csv) and [summary](results/timing.csv) cover 750 batches. [Two more runs](results/repeats/stability.csv) bring the total to 2,250 batches on the same device. The 1024³ blocked medians span 1.09135–1.09257 ms. At 63 × 67 × 71, the model drops from 8,423 to 5,299 sectors but the primary trial slows down. The direction reverses in one repeat. Small shapes show wide dispersion and few blocks. Avoid generalizing the largest-shape ratio.

[Source counts against timings](results/source_vs_device.csv) exclude stores and describe source load groups. At 1024³, the two shared kernels request 20,971,520 and 12,582,912 modeled sectors. Compiled instruction grouping and caches can change request and external byte counts. The [hardware context](results/hardware.txt) records WSL, driver 592.82, CUDA 13.2, sm_89, clock and power snapshots. The [device log](results/device.txt) records cuBLAS and runtime versions. Clocks were left dynamic. Background CPU and FPGA builds were possible.

**Instrumentation limits.** [Compute Sanitizer](results/sanitizer.txt) could not initialize the WDDM debugger. No clean memcheck is claimed. [Nsight Compute](results/profile.txt) returned ERR_NVGPUCTRPERM on the first request, so [counters.csv](results/counters.csv) has only headers. The runner requests global load transactions and sectors, DRAM reads and writes, active warps, registers, shared conflicts and stall percentages for a single checked 256³ launch per custom kernel when permitted. No admin, device-clock or counter-permission settings were changed. The measured time chart and the modeled sector chart answer different questions.

## Provenance

This standalone snapshot imports the [AI-generated baseline](archive/handoff), [baseline rerun](archive/local-baseline) and subsequent AI-assisted implementation, tests and measurements from the private architecture portfolio at `8d3357b63f31`. The import preserves the recorded results. Its commit represents packaging, with no individual authorship claim. Run `make -C archive/handoff replay host` in a copy to exercise the original drivers.
