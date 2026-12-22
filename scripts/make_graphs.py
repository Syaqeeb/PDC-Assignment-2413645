#!/usr/bin/env python3
"""Turn results/benchmark.csv into graphs and results/tables.md (needs matplotlib)."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "results"
rows = list(csv.DictReader(open(RESULTS / "benchmark.csv")))
DIFFS = ["16", "18", "20", "22"]


def pick(impl, config, mode, size):
    return next(r for r in rows if (r["impl"], r["config"], r["mode"], r["size"])
                == (impl, config, mode, str(size)))


def best(impl):   # lowest total mining time over the four difficulties
    configs = {r["config"] for r in rows if r["impl"] == impl}
    if not configs:
        return None
    return min(configs, key=lambda c: sum(float(pick(impl, c, "mine", d)["mean_ms"]) for d in DIFFS))


def plot(name, title, xlabel, ylabel, x, series):
    plt.figure(figsize=(7, 4))
    for label, y in series.items():
        plt.plot(x, y, marker="o", label=label)
    plt.title(title); plt.xlabel(xlabel); plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(RESULTS / "graphs" / name, dpi=150)
    plt.close()


(RESULTS / "graphs").mkdir(exist_ok=True)
omp, cuda = best("openmp"), best("cuda")
seq_ms = {d: float(pick("sequential", "1", "mine", d)["mean_ms"]) for d in DIFFS}
tables = [f"Best OpenMP: {omp}. Best CUDA block size: {cuda}.", "",
          "## A and B: mining time and speedup", "",
          "| Difficulty | Sequential ms | OpenMP ms | CUDA e2e ms | S OpenMP | S CUDA |",
          "|---|---|---|---|---|---|"]
speed = {}
for d in DIFFS:
    cells = [d, f"{seq_ms[d]:.2f}"]
    ratios = []
    for impl, config, label in (("openmp", omp, "OpenMP"), ("cuda", cuda, "CUDA")):
        if config is None:
            cells.append("-"); ratios.append("-"); continue
        t = float(pick(impl, config, "mine", d)["mean_ms"])
        cells.append(f"{t:.2f}"); ratios.append(f"{seq_ms[d] / t:.2f}")
        speed.setdefault(label, []).append(seq_ms[d] / t)
    tables.append("| " + " | ".join(cells + ratios) + " |")
plot("speedup.png", "Speedup vs difficulty", "Difficulty (bits)", "Speedup", DIFFS, speed)

threads = sorted({int(r["config"].split("-")[0]) for r in rows if r["impl"] == "openmp"})
base = float(pick("sequential", "1", "fixed", 1 << 24)["mean_ms"])
eff = {}
tables += ["", "## C: OpenMP scalability (FW-24)", "",
           "| Threads | Schedule | ms | Speedup | Efficiency % |", "|---|---|---|---|---|"]
for s in ("static", "dynamic"):
    for p in threads:
        t = float(pick("openmp", f"{p}-{s}", "fixed", 1 << 24)["mean_ms"])
        eff.setdefault(s, []).append(100 * base / t / p)
        tables.append(f"| {p} | {s} | {t:.2f} | {base / t:.2f} | {100 * base / t / p:.1f} |")
plot("efficiency.png", "OpenMP efficiency (FW-24)", "Threads", "Efficiency %", threads, eff)

if cuda:
    blocks = [64, 128, 256, 512]
    series = {}
    tables += ["", "## D: CUDA block size (FW-24)", "",
               "| Block | Grid | e2e ms | kernel ms | e2e MH/s | kernel MH/s |", "|---|---|---|---|---|---|"]
    for b in blocks:
        r = pick("cuda", str(b), "fixed", 1 << 24)
        series.setdefault("end-to-end", []).append(float(r["mhs"]))
        series.setdefault("kernel only", []).append(float(r["kernel_mhs"]))
        tables.append(f"| {b} | {(1 << 20) // b} | {r['mean_ms']} | {r['kernel_mean_ms']} | {r['mhs']} | {r['kernel_mhs']} |")
    plot("block_size.png", "CUDA throughput by block size (FW-24)", "Threads per block", "MH/s", blocks, series)

tables += ["", "## E and F: fixed-workload throughput", "",
           "| Candidates | Sequential MH/s | OpenMP MH/s | CUDA e2e MH/s | CUDA kernel MH/s |",
           "|---|---|---|---|---|"]
for e in (18, 20, 22, 24):
    n = 1 << e
    o = pick("openmp", omp, "fixed", n)["mhs"]
    c = pick("cuda", cuda, "fixed", n) if cuda else {"mhs": "-", "kernel_mhs": "-"}
    tables.append(f"| 2^{e} | {pick('sequential', '1', 'fixed', n)['mhs']} | {o} | {c['mhs']} | {c['kernel_mhs']} |")
(RESULTS / "tables.md").write_text("\n".join(tables) + "\n")
print("wrote results/tables.md and results/graphs/")
