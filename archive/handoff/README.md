# 02 · Separate coalescing from reuse in CUDA SGEMM

**Question.** When parallelizing a matrix product, how much can we save by changing the addresses requested by a warp? What extra savings come from sharing data between warps?

The three FP32 kernels compute row-major C[M,N] = A[M,K] × B[K,N] using 32 × 8 threads per block. The strided kernel moves lanes along output rows. The coalesced kernel moves them along columns. The tiled kernel keeps that mapping and shares an 8 × 32 tile of A and a 32 × 32 tile of B, with barriers before reading and before overwriting shared memory. Partial tiles use zero fill. A cuBLAS comparison computes the transposed product in column-major order with pedantic FP32 mode.

## What ran

- [Compiler output](results/compile.txt) records successful compilation for sm_89. The tiled kernel uses 5,120 shared bytes per block. The register and spill counts are specific to this build.
- [Host tests](results/host.csv) execute the same C++ kernel bodies with an OpenMP block emulator. Three matrix shapes and three layouts give nine cases. Every output is compared against double-precision CPU arithmetic on exactly representable inputs. The CPU harness tracks per-thread load indices. It checks source behavior only.
- [Python enumeration](results/model.csv) independently constructs load vectors. [RTL replay](results/replay.csv) drives them through the coalescer with refill enabled. The host, Python and RTL agree on request and sector counts in all nine cases.
- A compatible CUDA device was unavailable. GPU numerical results, event times, measured throughput, hardware counters and speedups are **pending**. There is no device timing CSV in this release.

## Work one example

For 32 × 32 × 32, the two direct kernels each issue 32 warps × 32 reduction steps × 2 source loads = 2,048 load instructions at warp granularity. In the strided version the lanes read 32 sectors of A and one broadcast sector of B at each step. Coalescing changes that to one broadcast sector of A and four sectors of B. Tiling needs only four blocks, each loading 8 rows of A and 32 rows of B. Each row fits four sectors.

| Layout | Warp load requests | Requested 32-byte sectors |
| --- | ---: | ---: |
| Strided | 2,048 | 33,792 |
| Coalesced | 2,048 | 5,120 |
| Shared-memory tiled | 160 | 640 |

The eightfold drop from 5,120 to 640 is a **source-level input-sector count**. Repeated reads count again. The model excludes stores, caches, compiler transformations, barriers, occupancy and instruction scheduling. The replay cycle column belongs to the educational coalescer. A GPU can serve multiple requests concurrently.

## Commands

```sh
make model           # generate traces.txt and results/model.csv
make replay          # uses 01_coalescer and Verilator
make host            # C++17 and OpenMP with 256 workers
make                 # compile with a CUDA toolkit and cuBLAS
make run             # correctness and timing on a compatible CUDA GPU
```

Run from this directory. If an installed driver needs an older toolkit, use its compatible toolkit to rebuild. The source expects a recent nvcc with support for the selected target. No administrator permissions are required by the benchmark itself.

The GPU harness compares each implementation against a double-precision reference on six shapes. It checks exact equality for dyadic inputs and absolute error at most `0.0002 + 0.00003 × |reference|` for decimal inputs. Outputs start as NaNs to detect missed writes. Each implementation receives five warmup launches. Timings rotate through four implementations with 21 batches of ten launches. CUDA events exclude allocations and host-to-device copies. The CSV reports p10, median, p90, maximum error and median GFLOP/s using 2MNK operations. These are repeated hot-buffer runs. Small cases may be dominated by launch overhead.

### Next experiment

On a GPU, archive `results/device.txt` and `results/timing.csv`. Profile the three kernels on one large matched shape with Nsight Compute's Memory Workload Analysis section. Keep separate runs for timing and profiling. Compare L1 global-load requests and sectors to the model, then check DRAM bytes. Investigate gaps through the emitted instructions, cache reuse and shared-memory synchronization. A lower source count alone cannot tell you which kernel wins.

## References

- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-in-matrix-multiplication-c-ab)
- [Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- [cuBLAS guide](https://docs.nvidia.com/cuda/cublas/index.html)
