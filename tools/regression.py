"""End-to-end regression of the umapx binary against umap-learn and (patched) umap-rs on prepared kNN stores.

Run (writes only under $TMPDIR/umapx-reg, reads the stores in place):

  /scratch/local/nano/home/bioinfo/scdeeptools/.venv/bin/python -I tools/regression.py [--quick] [--no-69k]

Needs the umap-rs evaluation helpers (umap_rs_eval_lib.py, path below), umap-learn in the same venv, the release
binary `umapx` (cargo build --release; override with --bin) and the patched umap-rs binary used by the lib.
Prints markdown tables on stdout (also saved to $TMPDIR/umapx-reg/report.md); raw runs go to runs.json there.
"""
import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

LIB_DIR = "/scratch/local/nano/home/orca/workspaces/scdeeptools/umap-rs-eval/docs/benchmarks"
TMP = Path(os.environ.get("TMPDIR", "/tmp"))
SCR = TMP / "umapx-reg"
SCR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(TMP / "umaprs" / "numba-cache"))
sys.path.insert(0, LIB_DIR)

import numpy as np  # noqa: E402
import umap_rs_eval_lib as L  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import peakmem  # noqa: E402

L.run_proc = peakmem.run_proc  # per-process peak RSS via GNU time; the lib's fork + wait4 reads the driver's peak

ap = argparse.ArgumentParser()
ap.add_argument("--bin", default=str(TMP / "cargo-target-umapx-cli" / "release" / "umapx"))
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--datasets", nargs="+", default=["brain10k", "bmmc"])
ap.add_argument("--no-69k", action="store_true")
ap.add_argument("--no-mindist", action="store_true")
ap.add_argument("--quick", action="store_true", help="two seeds, brain10k only, no 69k (smoke test)")
A = ap.parse_args()
if A.quick:
    A.seeds, A.datasets, A.no_69k = [0, 1], ["brain10k"], True
K, T = 16, A.threads
METRICS = ["knn_pres", "trust", "sil_label", "purity_label", "sil_leiden"]
(SCR / "in").mkdir(exist_ok=True)
(SCR / "layouts").mkdir(exist_ok=True)


def prep(d, k=K):
    i, s = L.knn(d, k)
    pi, pd_ = SCR / "in" / f"{d['name']}_idx.npy", SCR / "in" / f"{d['name']}_dist.npy"
    np.save(pi, i.astype(np.int32))
    np.save(pd_, s.astype(np.float32))
    return pi, pd_


def run_umapx(d, tag, mode="deterministic", seed=0, min_dist=0.1, threads=T, init_kind="spectral"):
    pi, pd_ = prep(d)
    out = SCR / "layouts" / f"{tag}.npy"
    cmd = [A.bin, "--knn-idx", str(pi), "--knn-dist", str(pd_), "-o", str(out), "--min-dist", str(min_dist), "--mode", mode,
           "--seed", str(seed), "--threads", str(threads), "--init-kind", init_kind]
    j, wall, rss = L.run_proc(cmd)
    j.update(wall_s=wall, peak_rss_mb=rss, own_s=j["total"])
    return np.load(out), j


def timed_learn(d, tag, seed, min_dist=0.1, threads=T):
    Y, j = L.run_learn(d, K, min_dist=min_dist, init="spectral", seed=seed, threads=threads, tag=tag)
    j["own_s"] = j["fit_s"]  # warm fit (graph + init + SGD), excludes import and JIT warm-up
    return Y, j


def timed_rs(d, tag, init, seed, min_dist=0.1, variant="fixed", threads=T):
    Y, j = L.run_rs(d, K, min_dist=min_dist, init=init, seed=seed, threads=threads, tag=tag, variant=variant)
    j["own_s"] = next((j[x] for x in ("total_s", "layout_s", "fit_s", "optimize_s") if x in j), float("nan"))
    return Y, j


def collect(d, do_quality=True):
    """All runs of one dataset: dict tool -> list of dict(Y, info, q, seed)."""
    n = d["name"]
    R = {}

    def add(tool, seed, Y, j):
        q = L.quality(d, Y) if do_quality else {}
        R.setdefault(tool, []).append(dict(Y=Y, j=j, q=q, seed=seed))
        print(f"  [{n}] {tool} seed={seed} wall={j['wall_s']:.1f}s own={j['own_s']:.1f}s", file=sys.stderr, flush=True)

    for s in A.seeds:
        add("umapx-det", s, *run_umapx(d, f"{n}_det_s{s}", "deterministic", s))
        add("umapx-par", s, *run_umapx(d, f"{n}_par_s{s}", "parallel", s))
        add("learn-seeded", s, *timed_learn(d, f"ul_{n}_seed{s}", s))
        add("learn-unseeded", s, *timed_learn(d, f"ul_{n}_unseeded_r{s}", -1))
        add("rs-random", s, *timed_rs(d, f"rs_{n}_random_s{s}", "random", s))
        add("rs-pca", s, *timed_rs(d, f"rs_{n}_pca_s{s}", "pca", s))
    # repeat runs for determinism: same seed again (umapx at 16 threads and at 4 threads), parallel twice more
    s0 = A.seeds[0]
    R["det-repeat"] = [run_umapx(d, f"{n}_det_s{s0}_rep", "deterministic", s0)[0],
                       run_umapx(d, f"{n}_det_s{s0}_t4", "deterministic", s0, threads=4)[0]]
    R["par-repeat"] = [run_umapx(d, f"{n}_par_s{s0}_rep{i}", "parallel", s0)[0] for i in range(2)]
    return R


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():.4f} +- {v.std():.4f}" if len(v) > 1 else f"{v.mean():.4f}"


def md_table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def pairs(a, b):
    """Index pairs between two run lists (all distinct pairs within one list, all cross pairs between two)."""
    if a is b:
        return [(x["Y"], y["Y"]) for x, y in itertools.combinations(a, 2)]
    return [(x["Y"], y["Y"]) for x in a for y in b]


def agree(d, P):
    if not P:
        return None
    r = [L.agreement(x, y, d["leiden"]) for x, y in P]
    return {k: np.array([x[k] for x in r]) for k in r[0]}


def report_dataset(d, R):
    n = d["name"]
    out = [f"### {n} (n={len(d['X'])}, k={K}, min_dist 0.1, {T} threads, seeds {A.seeds})\n"]
    tools = [t for t in R if "repeat" not in t]
    rows = []
    for t in tools:
        runs = R[t]
        rows.append([t] + [ms([r["q"][m] for r in runs]) if runs[0]["q"].get(m) is not None else "-" for m in METRICS])
    out += ["Quality (mean +- sd over runs; higher is better for all five):\n", md_table(["tool"] + METRICS, rows), ""]
    rows = []
    for t in tools:
        runs = R[t]
        rows.append([t, f"{np.mean([r['j']['wall_s'] for r in runs]):.2f}", f"{np.mean([r['j']['own_s'] for r in runs]):.2f}",
                     f"{np.mean([r['j']['peak_rss_mb'] for r in runs]):.0f}"])
    out += ["Time and memory (wall = whole process incl. import / npy load / JIT warm-up; in-tool = umapx total, umap-learn warm fit, umap-rs own timer if reported):\n",
            md_table(["tool", "wall s", "in-tool s", "peak RSS MB"], rows), ""]
    rows = [[r["seed"], f"{r['j']['load_s']:.2f}", f"{r['j']['graph_s']:.2f}", f"{r['j']['init_s']:.2f}", f"{r['j']['sgd_s']:.2f}", f"{r['j']['total']:.2f}",
             f"{r['j']['a']:.5f}", f"{r['j']['b']:.5f}", r["j"]["epochs"]] for t in ("umapx-det", "umapx-par") for r in R[t]]
    lab = [f"{t[-3:]} s{r[0]}" for t in ("umapx-det", "umapx-par") for r in [[x["seed"]] for x in R[t]]]
    rows = [[lab[i]] + r[1:] for i, r in enumerate(rows)]
    out += ["umapx breakdown:\n", md_table(["run", "load_s", "graph_s", "init_s", "sgd_s", "total", "a", "b", "epochs"], rows), ""]
    # determinism
    s0 = A.seeds[0]
    det0 = [r for r in R["umapx-det"] if r["seed"] == s0][0]["Y"]
    par0 = [r for r in R["umapx-par"] if r["seed"] == s0][0]["Y"]
    rows = [["umapx deterministic, same seed, rerun (16 threads)", f"{L.procrustes_disparity(det0, R['det-repeat'][0]):.3e}", f"{float((det0 == R['det-repeat'][0]).all())}"],
            ["umapx deterministic, same seed, 4 vs 16 threads", f"{L.procrustes_disparity(det0, R['det-repeat'][1]):.3e}", f"{float((det0 == R['det-repeat'][1]).all())}"]]
    pp = [par0] + R["par-repeat"]
    for i, j_ in itertools.combinations(range(3), 2):
        rows.append([f"umapx parallel, same seed, run {i} vs {j_}", f"{L.procrustes_disparity(pp[i], pp[j_]):.3e}", f"{float((pp[i] == pp[j_]).all())}"])
    out += ["Run-to-run (same seed): Procrustes disparity and bit-identical flag:\n", md_table(["pair", "procrustes", "bit-identical"], rows), ""]
    # agreement
    ls, lu = R["learn-seeded"], R["learn-unseeded"]
    base = agree(d, pairs(ls, ls))
    spec = [("learn seeded vs learn seeded (BASELINE seed-to-seed)", ls, ls), ("learn unseeded vs learn unseeded", lu, lu),
            ("learn seeded vs learn unseeded", ls, lu), ("umapx-det seed-to-seed", R["umapx-det"], R["umapx-det"]),
            ("umapx-par seed-to-seed", R["umapx-par"], R["umapx-par"]), ("umapx-det vs learn seeded", R["umapx-det"], ls),
            ("umapx-par vs learn seeded", R["umapx-par"], ls), ("umapx-det vs umapx-par", R["umapx-det"], R["umapx-par"]),
            ("rs-random vs learn seeded", R["rs-random"], ls), ("rs-pca vs learn seeded", R["rs-pca"], ls),
            ("rs-random vs umapx-det", R["rs-random"], R["umapx-det"])]
    rows, ag = [], {}
    for name, a, b in spec:
        v = agree(d, pairs(a, b))
        ag[name] = v
        if v is None:
            continue
        rows.append([name, len(v["procrustes"])] + [ms(v[k]) for k in ("procrustes", "knn_overlap", "centroid_rho")])
    out += ["Layout agreement (mean +- sd over pairs; procrustes: lower = closer, knn_overlap and centroid_rho: higher = closer):\n",
            md_table(["pair of tools", "pairs", "procrustes", "knn_overlap", "centroid_rho"], rows), ""]
    # acceptance
    out += ["Acceptance vs umap-learn's own noise (noise range = min..max over its seeded and unseeded runs; metric = mean over seeds):\n"]
    rows = []
    for t in ("umapx-det", "umapx-par", "rs-random", "rs-pca"):
        for m in METRICS:
            if R[t][0]["q"].get(m) is None:
                continue
            ref = [r["q"][m] for r in ls + lu]
            x = float(np.mean([r["q"][m] for r in R[t]]))
            lo, hi, mu, sd = min(ref), max(ref), float(np.mean(ref)), float(np.std(ref))
            verdict = "within" if lo <= x <= hi else ("ABOVE (better)" if x > hi else "BELOW (worse)")
            rows.append([t, m, f"{x:.4f}", f"{lo:.4f}..{hi:.4f}", f"{(x - mu) / sd:+.1f}" if sd > 0 else "n/a", verdict])
    out += [md_table(["tool", "metric", "tool mean", "learn range", "z (learn sd)", "verdict"], rows), ""]
    rows = []
    b = ag["learn seeded vs learn seeded (BASELINE seed-to-seed)"]
    for name in ("umapx-det vs learn seeded", "umapx-par vs learn seeded", "rs-random vs learn seeded", "rs-pca vs learn seeded"):
        v = ag[name]
        for k, lower_better in (("procrustes", True), ("knn_overlap", False)):
            x = float(v[k].mean())
            lo, hi = float(b[k].min()), float(b[k].max())
            ok = (x <= hi) if lower_better else (x >= lo)
            rows.append([name, k, f"{x:.4f}", f"{lo:.4f}..{hi:.4f}", f"{x / float(b[k].mean()):.2f}", "within baseline" if ok else "WORSE than baseline"])
    out += ["Between-tool agreement vs the umap-learn seed-to-seed baseline:\n", md_table(["pair", "metric", "mean", "baseline range", "x baseline mean", "verdict"], rows), ""]
    return "\n".join(out)


def mindist_section():
    d = L.load("brain10k")
    out = ["### min_dist 0.4 and 0.8 on brain10k (seed 0): curve parameters\n"]
    rows = []
    for md in (0.4, 0.8):
        Yx, jx = run_umapx(d, f"brain10k_md{md}", "deterministic", 0, min_dist=md)
        Yl, jl = timed_learn(d, f"ul_brain10k_md{md}_seed0", 0, min_dist=md)
        Yr, jr = timed_rs(d, f"rs_brain10k_md{md}_pca", "pca", 0, min_dist=md)
        Ya, ja = timed_rs(d, f"rs_brain10k_md{md}_asis", "pca", 0, min_dist=md, variant="asis")
        ra, rb = abs(jx["a"] / jl["a"] - 1), abs(jx["b"] / jl["b"] - 1)
        same = bool(ra < 1e-4 and rb < 1e-4)
        qs = {n: L.quality(d, Y) for n, Y in (("umapx-det", Yx), ("learn-seeded", Yl), ("rs-fixed-pca", Yr), ("rs-asis-pca", Ya))}
        ab = lambda j: (f"{j['a']:.6f}", f"{j['b']:.6f}") if "a" in j else ("n/a", "n/a")  # noqa: E731
        for n, j, Y in (("umapx-det", jx, Yx), ("learn-seeded", jl, Yl), ("rs-fixed-pca", jr, Yr), ("rs-asis-pca", ja, Ya)):
            rows.append([md, n, *ab(j), f"{L.procrustes_disparity(Y, Yl):.4f}", f"{L.knn_overlap(Y, Yl):.4f}"] + [f"{qs[n][m]:.4f}" for m in METRICS])
        out.append(f"min_dist {md}: umapx a,b equal umap-learn's (rel diff a {ra:.1e}, b {rb:.1e}; pass = both < 1e-4): **{same}** (umapx a={jx['a']!r} b={jx['b']!r}; learn a={jl['a']!r} b={jl['b']!r})\n")
    out += [md_table(["min_dist", "tool", "a", "b", "procrustes vs learn", "knn_overlap vs learn"] + METRICS, rows), ""]
    return "\n".join(out)


def timing69k():
    d = L.load("bmmc69k")
    out = [f"### bmmc69k timing (n={len(d['X'])}, k={K}, {T} threads, single run per tool, seed 0)\n"]
    res = []
    for tool, fn in (("umapx-det", lambda: run_umapx(d, "bmmc69k_det", "deterministic", 0)), ("umapx-par", lambda: run_umapx(d, "bmmc69k_par", "parallel", 0)),
                     ("learn-unseeded", lambda: timed_learn(d, "ul_bmmc69k_unseeded", -1)), ("learn-seeded", lambda: timed_learn(d, "ul_bmmc69k_seed0", 0)),
                     ("rs-random", lambda: timed_rs(d, "rs_bmmc69k_random", "random", 0)), ("rs-pca", lambda: timed_rs(d, "rs_bmmc69k_pca", "pca", 0))):
        Y, j = fn()
        res.append((tool, Y, j))
        print(f"  [bmmc69k] {tool} wall={j['wall_s']:.1f}s", file=sys.stderr, flush=True)
    ref = [Y for t, Y, j in res if t == "learn-seeded"][0]
    rows = [[t, f"{j['wall_s']:.1f}", f"{j['own_s']:.1f}", f"{j['peak_rss_mb']:.0f}", f"{L.knn_overlap(Y, ref):.4f}" if t != "learn-seeded" else "-"] for t, Y, j in res]
    out += [md_table(["tool", "wall s", "in-tool s", "peak RSS MB", "knn_overlap vs learn seeded"], rows), ""]
    return "\n".join(out)


def main():
    t0 = time.time()
    parts = [f"# umapx regression run\n\nbinary: {A.bin}; umap-learn {__import__('umap').__version__}; threads {T}; seeds {A.seeds}\n"]
    for nm in A.datasets:
        d = L.load(nm)
        R = collect(d)
        parts.append(report_dataset(d, R))
    if not A.no_mindist and "brain10k" in A.datasets:
        parts.append(mindist_section())
    if not A.no_69k and (L.STORES / "bmmc69k.zarr").exists():
        parts.append(timing69k())
    parts.append(f"(total {time.time() - t0:.0f}s)")
    text = "\n".join(parts)
    (SCR / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
