"""Peak-memory comparison only (minutes, not the 14 of regression.py): per-process peak RSS of each tool run.

  /scratch/local/nano/home/bioinfo/scdeeptools/.venv/bin/python -I tools/memory.py --bin $TMPDIR/cargo-target-umapx-mem/release/umapx

Peak RSS comes from tools/peakmem.py (GNU time around each tool, independent of this driver's size). Writes
$TMPDIR/umapx-mem/{runs.json,report.md}; reads the stores in place.
"""
import argparse
import json
import os
import sys
from pathlib import Path

LIB_DIR = "/scratch/local/nano/home/orca/workspaces/scdeeptools/umap-rs-eval/docs/benchmarks"
TMP = Path(os.environ.get("TMPDIR", "/tmp"))
SCR = TMP / "umapx-mem"
(SCR / "in").mkdir(parents=True, exist_ok=True)
(SCR / "layouts").mkdir(exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(TMP / "umaprs" / "numba-cache"))
sys.path.insert(0, LIB_DIR)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import peakmem  # noqa: E402
import umap_rs_eval_lib as L  # noqa: E402

L.run_proc = peakmem.run_proc  # the lib's run_rs / run_learn call this by module global name

ap = argparse.ArgumentParser()
ap.add_argument("--bin", default=str(TMP / "cargo-target-umapx-mem" / "release" / "umapx"))
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--repeats", type=int, default=2, help="runs per tool and dataset")
ap.add_argument("--datasets", nargs="+", default=["brain10k", "bmmc", "bmmc69k"])
A = ap.parse_args()
K, T = 16, A.threads
TOOLS = ["umapx-det", "umapx-par", "learn-seeded", "learn-unseeded", "rs-pca"]


def run(tool, d, rep):
    n = d["name"]
    if tool.startswith("umapx"):
        i, s = L.knn(d, K)
        pi, pd_ = SCR / "in" / f"{n}_idx.npy", SCR / "in" / f"{n}_dist.npy"
        np.save(pi, i.astype(np.int32))
        np.save(pd_, s.astype(np.float32))
        mode = "deterministic" if tool.endswith("det") else "parallel"
        cmd = [A.bin, "--knn-idx", str(pi), "--knn-dist", str(pd_), "-o", str(SCR / "layouts" / f"{n}_{tool}.npy"), "--min-dist", "0.1",
               "--mode", mode, "--seed", "0", "--threads", str(T), "--init-kind", "spectral"]
        return peakmem.run_proc(cmd)[2]
    if tool.startswith("learn"):
        seed = 0 if tool.endswith("seeded") and not tool.endswith("unseeded") else -1
        return L.run_learn(d, K, init="spectral", seed=seed, threads=T, tag=f"mem_{n}_{tool}_{rep}")[1]["peak_rss_mb"]
    return L.run_rs(d, K, init="pca", seed=0, threads=T, tag=f"mem_{n}_{tool}_{rep}", variant="fixed")[1]["peak_rss_mb"]


def main():
    res = {}
    for nm in A.datasets:
        d = L.load(nm)
        n = len(d["X"])
        for tool in TOOLS:
            v = [run(tool, d, r) for r in range(A.repeats)]
            res[f"{nm}/{tool}"] = dict(n=n, peak_mb=v)
            print(f"  [{nm}] {tool} {[round(x) for x in v]} MB", file=sys.stderr, flush=True)
    (SCR / "runs.json").write_text(json.dumps(res, indent=1))
    rows = ["| dataset (cells) | tool | peak MB, run 1 | run 2 | mean | MB / 1000 cells |", "|---|---|---|---|---|---|"]
    for k, r in res.items():
        nm, tool = k.split("/")
        v = r["peak_mb"]
        rows.append(f"| {nm} ({r['n']}) | {tool} | " + " | ".join(f"{x:.0f}" for x in v[:2]) + f" | {np.mean(v):.0f} | {np.mean(v) / r['n'] * 1000:.1f} |")
    text = "\n".join(rows)
    (SCR / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
