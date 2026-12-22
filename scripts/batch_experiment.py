import csv, re, statistics, subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIZES = [2**e for e in (14, 16, 18, 20, 22, 24)]
TESTS = {
    "mine_d22": ["--mode", "mine", "--difficulty", "22"],
    "fixed_2^24": ["--mode", "fixed", "--difficulty", "20", "--count", str(2**24)],
}

rows = []
for name, args in TESTS.items():
    means = []
    for batch in SIZES:
        times = []
        for _ in range(5):
            out = subprocess.run(["./mining_cuda", "--block", "256", "--batch", str(batch)] + args,
                                 capture_output=True, text=True, check=True).stdout
            r = dict(re.findall(r"(\w+)=(\S+)", out))
            times.append(float(r["e2e_ms"]))
        means.append(statistics.mean(times))
        rows.append([name, batch, means[-1], statistics.stdev(times), r["hashes"], r["nonce"]])
        print(rows[-1])
    plt.plot(SIZES, means, marker="o", label=name)

with open("results/batch.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["test", "batch", "mean_ms", "stdev_ms", "hashes", "nonce"])
    w.writerows(rows)

plt.xscale("log", base=2)
plt.xlabel("Batch size (nonces per launch)")
plt.ylabel("End-to-end time (ms)")
plt.legend()
plt.savefig("results/graphs/batch_size.png", dpi=150)
