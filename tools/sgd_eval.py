"""Quality / timing evaluation of umapx::sgd against umap-learn 0.5.12 (brain10k, bmmc), same init, same kNN (k=16).

Run: NUMBA_CACHE_DIR=$TMPDIR/umaprs/numba-cache /scratch/local/nano/home/bioinfo/scdeeptools/.venv/bin/python -I tools/sgd_eval.py
     [--sets brain10k bmmc] [--rounds 1 2 4] [--skip-learn] [--timing]
Needs the eval helpers (umap_rs_eval_lib.py) and the stores in $TMPDIR/umaprs/stores (read in place, never written).
Scratch (init arrays, layouts) goes to $TMPDIR/umapx-sgd/.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

LIB = "/scratch/local/nano/home/orca/workspaces/scdeeptools/umap-rs-eval/docs/benchmarks"
sys.path.insert(0, LIB)
import umap_rs_eval_lib as L  # noqa: E402

TMP = Path(os.environ["TMPDIR"])
W = TMP / "umapx-sgd"
W.mkdir(exist_ok=True)
EX = TMP / "cargo-target-umapx-sgd" / "release" / "examples" / "sgd_eval"
K = 16


def prep(d):
    name = d["name"]
    i, s = L.knn(d, K)
    i.astype("<i4").tofile(W / f"{name}.knn_idx.i32")
    s.astype("<f4").tofile(W / f"{name}.knn_dist.f32")
    pc = d["X"][:, :2].astype(np.float64)
    init = (pc * (10.0 / np.abs(pc).max())).astype(np.float32)  # umap-learn's scaling of a non-random init
    init += np.random.default_rng(0).normal(scale=1e-4, size=init.shape).astype(np.float32)
    init.astype("<f4").tofile(W / f"{name}.init.f32")
    np.save(W / f"{name}.init.npy", init)
    return init


def rust(name, mode, threads, seed, rounds=2, reps=1, epochs=None):
    out = W / f"{name}.{mode}.r{rounds}.t{threads}.s{seed}.f32"
    cmd = [str(EX), str(W), name, str(out), "--mode", mode, "--threads", str(threads), "--seed", str(seed), "--rounds", str(rounds), "--reps", str(reps)]
    if epochs:
        cmd += ["--epochs", str(epochs)]
    j = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
    return np.fromfile(out, dtype="<f4").reshape(-1, 2), j


def row(d, Y, ref=None):
    q = L.quality(d, Y)
    r = dict(trust=q["trust"], knn=q["knn_pres"], purity=q.get("purity_label", float("nan")), sil=q.get("sil_label", float("nan")))
    if ref is not None:
        r["procr"] = L.procrustes_disparity(Y, ref)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["brain10k", "bmmc"])
    ap.add_argument("--rounds", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--skip-learn", action="store_true")
    ap.add_argument("--timing", action="store_true")
    a = ap.parse_args()
    for name in a.sets:
        d = L.load(name)
        prep(d)
        n = len(d["X"])
        res = {}
        refs = {}
        if not a.skip_learn:
            for seed in (0, 1):
                Y, j = L.run_learn(d, K, init=f"npy:{W / (name + '.init.npy')}", seed=seed, threads=16)
                refs[f"learn_s{seed}"] = Y
                np.save(W / f"{name}.learn_s{seed}.npy", Y)
                res[f"learn_s{seed}"] = dict(j, **row(d, Y, None))
        else:
            for seed in (0, 1):
                refs[f"learn_s{seed}"] = np.load(W / f"{name}.learn_s{seed}.npy")
        ref0, ref1 = refs["learn_s0"], refs["learn_s1"]
        print(f"== {name} n={n}", flush=True)
        print("learn s0 vs s1 procrustes", L.procrustes_disparity(ref0, ref1))
        cfgs = [("parallel", 16, 0, 2)] + [("deterministic", 16, 0, r) for r in a.rounds]
        cfgs += [("deterministic", 16, 1, a.rounds[0] if 2 not in a.rounds else 2)]
        for key, y in refs.items():
            r = row(d, y, ref0 if key != "learn_s0" else ref1)
            print(f"{key:28s}", {k: round(v, 4) for k, v in r.items()})
        for mode, th, seed, rounds in cfgs:
            Y, j = rust(name, mode, th, seed, rounds)
            r = row(d, Y, ref0)
            r2 = L.procrustes_disparity(Y, ref1)
            print(f"{mode[:5]} r{rounds} s{seed} t{th:2d} {j['times'][0]:.2f}s", {k: round(v, 4) for k, v in r.items()}, "procr_vs_s1", round(r2, 4), flush=True)
        if a.timing:
            for mode, rounds in (("parallel", 4), ("deterministic", 4)):
                for th in (1, 4, 16):
                    _, j = rust(name, mode, th, 0, rounds, reps=3)
                    print("TIMING", name, mode, th, [round(t, 3) for t in j["times"]], j["hash"], flush=True)


if __name__ == "__main__":
    main()
