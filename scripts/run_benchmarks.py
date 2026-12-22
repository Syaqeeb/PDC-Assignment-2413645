#!/usr/bin/env python3
"""Build all miners, run every configuration 5 times, write results/*.csv."""
import csv, os, platform, re, shutil, statistics, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BUILD = ROOT / "build"
EXE = ".exe" if os.name == "nt" else ""
REPEATS = int(os.environ.get("REPEATS", "5"))
DIFFS = [16, 18, 20, 22]
COUNTS = [1 << 18, 1 << 20, 1 << 22, 1 << 24]


def build(name, command):
    print("building", name, flush=True)
    subprocess.run(command + ["-o", str(BUILD / (name + EXE))], cwd=ROOT, check=True)
    return str(BUILD / (name + EXE))


def run(command):
    out = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return dict(re.findall(r"(\w+)=(\S+)", out))


def output_of(command):
    if not shutil.which(command[0]):
        return command[0] + ": not found\n"
    return subprocess.run(command, capture_output=True, text=True).stdout


def main():
    BUILD.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    cpus = os.cpu_count()
    seq = build("mining_cpu", ["g++", "-O3", "sequential/mining_cpu.cpp", "-lcrypto"])
    omp = build("mining_openmp", ["g++", "-O3", "-fopenmp", "openmp/mining_openmp.cpp", "-lcrypto"])
    cuda = None
    if shutil.which("nvcc") and shutil.which("nvidia-smi"):
        cuda = build("mining_cuda", ["nvcc", "-std=c++17", "-O3", "cuda/mining_cuda.cu"])
    else:
        print("no nvcc or NVIDIA GPU: CUDA runs skipped")

    info = [platform.platform(), f"logical CPUs: {cpus}"]
    info += [output_of(c) for c in (["lscpu"], ["nvidia-smi"], ["nvcc", "--version"],
                                    ["g++", "--version"], ["openssl", "version"])]
    info.append("flags: g++ -O3 (-fopenmp); nvcc -std=c++17 -O3")
    (RESULTS / "environment.txt").write_text("\n".join(info))

    configs = [("sequential", "1", [seq])]
    for t in sorted({1, 2, 4, 8, cpus}):
        for s in ("static", "dynamic"):
            configs.append(("openmp", f"{t}-{s}", [omp, "--threads", str(t), "--schedule", s]))
    if cuda:
        for b in (64, 128, 256, 512):
            configs.append(("cuda", str(b), [cuda, "--block", str(b)]))

    workloads = [("mine", d, ["--mode", "mine", "--difficulty", str(d)]) for d in DIFFS]
    workloads += [("fixed", n, ["--mode", "fixed", "--difficulty", "20", "--count", str(n)])
                  for n in COUNTS]

    raw, summary, reference = [], [], {}
    for mode, size, args in workloads:
        for impl, config, command in configs:   # sequential runs first
            times, kernel, hashes = [], [], []
            for r in range(1, REPEATS + 1):
                res = run(command + args)
                ms = float(res.get("e2e_ms") or res["elapsed_ms"])
                answer = (res["found"], res["nonce"])
                expected = reference.setdefault((mode, size), answer)
                if answer != expected:
                    sys.exit(f"WRONG RESULT {impl} {config} {mode} {size}: {answer} != {expected}")
                times.append(ms)
                hashes.append(int(res["hashes"]))
                if "kernel_ms" in res:
                    kernel.append(float(res["kernel_ms"]))
                raw.append([impl, config, mode, size, r, ms, res.get("kernel_ms", ""),
                            res["hashes"], res["nonce"], res.get("digest", "")])
            mean = statistics.mean(times)
            sd = statistics.stdev(times) if len(times) > 1 else 0.0
            h = statistics.mean(hashes)
            k = statistics.mean(kernel) if kernel else None
            summary.append([impl, config, mode, size, REPEATS, f"{mean:.3f}", f"{sd:.3f}",
                            f"{k:.3f}" if k else "", f"{statistics.stdev(kernel):.3f}" if len(kernel) > 1 else "",
                            f"{h:.0f}", f"{h / mean / 1000:.3f}", f"{h / k / 1000:.3f}" if k else ""])
            print(f"{mode} {size} {impl} {config}: {mean:.2f} ms (sd {sd:.2f})", flush=True)

    for name, header, rows in (
        ("raw.csv", "impl,config,mode,size,run,time_ms,kernel_ms,hashes,nonce,digest", raw),
        ("benchmark.csv", "impl,config,mode,size,runs,mean_ms,stdev_ms,kernel_mean_ms,"
                          "kernel_stdev_ms,hashes,mhs,kernel_mhs", summary)):
        with open(RESULTS / name, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header.split(","))
            w.writerows(rows)


if __name__ == "__main__":
    main()
