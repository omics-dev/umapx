"""Per-process peak RSS, independent of the (large) Python driver.

Why the lib's `run_proc` is wrong: it forks from the driver, which holds hundreds of MB, and the child's
`ru_maxrss` starts from the parent's peak, so every tool reads about the driver's size. Here the command is run
as `/usr/bin/time -v CMD`: GNU time is a tiny process that forks and execs CMD itself, so the `wait4` rusage it
reports ("Maximum resident set size") belongs to CMD and its reaped descendants only (the whole process tree of
the tool; umap-learn's numba threads are in-process).

`run_proc(cmd, env)` has the same contract as the lib's: returns (last stdout line parsed as JSON, wall_s, peak_rss_mb).
`python -I tools/peakmem.py --selftest` checks the method (allocator of known size, stability, driver-size independence).
"""
import json
import os
import re
import subprocess
import tempfile
import time

TIME = "/usr/bin/time"


def run_raw(cmd, env=None):
    """Run cmd under GNU time; returns (returncode, stdout, stderr, wall_s, peak_rss_mb)."""
    e = dict(os.environ, **(env or {}))
    with tempfile.NamedTemporaryFile("r", suffix=".time") as f:
        t = time.perf_counter()
        p = subprocess.run([TIME, "-v", "-o", f.name] + [str(c) for c in cmd], capture_output=True, text=True, env=e)
        wall = time.perf_counter() - t
        txt = f.read()
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", txt)
    if not m:
        raise RuntimeError(f"no rss in time output for {cmd[0]}: {txt[-500:]}{p.stderr[-500:]}")
    return p.returncode, p.stdout, p.stderr, wall, int(m.group(1)) / 1024


def run_proc(cmd, env=None):
    rc, out, err, wall, rss = run_raw(cmd, env)
    if rc != 0:
        raise RuntimeError(f"{cmd[0]} failed ({rc}): {err[-2000:]}")
    return json.loads(out.strip().splitlines()[-1]), wall, rss


def _selftest():
    import sys

    py = sys.executable
    alloc = lambda mb: [py, "-I", "-c", f"import numpy as np;a=np.ones({mb}*2**20//8);print('{{}}')"]  # noqa: E731
    base = run_raw([py, "-I", "-c", "print(1)"])[4]
    print(f"empty python: {base:.0f} MB")
    for mb in (100, 500):
        v = [run_raw(alloc(mb))[4] for _ in range(3)]
        print(f"python+numpy allocating {mb} MB: {[round(x) for x in v]} MB")
    # big driver: hold 800 MB here, then measure a tiny child; the lib's fork-based reading would show about 800
    hog = bytearray(800 * 2**20)
    hog[::4096] = b"x" * len(hog[::4096])
    print(f"driver now holds ~800 MB; tiny child reads {run_raw([py, '-I', '-c', 'print(1)'])[4]:.0f} MB")
    print(f"driver-independent check: 500 MB allocator reads {run_raw(alloc(500))[4]:.0f} MB")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        _selftest()
