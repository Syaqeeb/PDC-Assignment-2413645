# Parallel Proof-of-Work Nonce Discovery

## Requirements
g++ with OpenMP, OpenSSL development files, Python 3 with matplotlib, and for
CUDA an NVIDIA GPU with the CUDA Toolkit.

## Compile (from the project root)
    g++ -O3 sequential/mining_cpu.cpp -lcrypto -o mining_cpu
    g++ -O3 -fopenmp openmp/mining_openmp.cpp -lcrypto -o mining_openmp
    nvcc -std=c++17 -O3 cuda/mining_cuda.cu -o mining_cuda

## Run
Mining mode:
    ./mining_cpu --mode mine --difficulty 20
    ./mining_openmp --mode mine --difficulty 20 --threads 4 --schedule dynamic
    ./mining_cuda --mode mine --difficulty 20 --block 256
Fixed-workload mode:
    ./mining_cpu --mode fixed --count 1048576 --difficulty 20
    ./mining_openmp --mode fixed --count 1048576 --difficulty 20 --threads 4 --schedule static
    ./mining_cuda --mode fixed --count 1048576 --difficulty 20 --block 256

## Benchmarks
    python3 scripts/run_benchmarks.py    # results/*.csv and environment.txt
    python3 scripts/make_graphs.py       # results/tables.md and graphs/

## CUDA batch size experiment (extra)
`--batch` sets the number of nonces per kernel launch (default 1048576).
Build `mining_cuda` in the project root and run the benchmarks first, then:

    python3 scripts/batch_experiment.py  # results/batch.csv and graphs/batch_size.png

## Partner 2410493 changes

### Added
| File | What it does | Why |
|---|---|---|
| `cuda/mining_cuda.cu` | GPU miner | Task 3 was missing |
| `cuda/cuda_check.cuh` | Reports CUDA errors | Follows the Chapter 9 example |
| `scripts/run_benchmarks.py` | Runs every configuration 5 times | Repeats, mean and standard deviation are required |
| `scripts/make_graphs.py` | Tables and graphs | Speedup, efficiency and throughput for the report |
| `scripts/batch_experiment.py` | Tests CUDA batch sizes | Extra experiment |

### Changed
| File | What changed | Why |
|---|---|---|
| `openmp/mining_openmp.cpp` | Searches in windows, uses `reduction`, prints the digest | The old loop kept going after finding the answer, and the digest is a required output |
| `README.md` | CUDA, benchmark and batch instructions | It only covered sequential and OpenMP |
| `.gitignore` | Ignores `build/` | Keeps compiled programs out of the repository |

### OpenMP early-exit fix

Before:

```cpp
#pragma omp for schedule(runtime)
for (uint64_t n = 0; n < limit; ++n) {    // limit = 4,294,967,296
    ...
    if (!fixed && stopped && n > cur_best) continue;   // skips hashing only
```

An OpenMP `for` loop can't simply `break`, so `continue` was used. It skips the hashing, but the loop still visits every remaining number. At difficulty 16 the answer is 186,992, yet it kept counting to 4.29 billion.

After:

```cpp
for (uint64_t base = 0; base < limit && best == UINT64_MAX; base += window) {
    #pragma omp parallel for ... reduction(min:best) reduction(+:hashes)
    for (uint64_t n = base; n < end; ++n) {
        ...
        if (valid_digest(d, diff) && n < best) best = n;
    }
}
```

### Removed
The old files in `results/`: they covered only some of the tests, and the OpenMP timings were affected by the early-exit bug.

`sequential/mining_cpu.cpp` is unchanged.
