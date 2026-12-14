"""Generate tests/fixtures/ab_reference.tsv from umap-learn's find_ab_params.

Run: python -I tools/gen_ab_reference.py > tests/fixtures/ab_reference.tsv
"""
from umap.umap_ import find_ab_params

print("spread\tmin_dist\ta\tb")
for spread in (0.5, 1.0, 1.5, 2.0):
    for md in (0.001, 0.01, 0.1, 0.25, 0.4, 0.5, 0.8, 1.0):
        if md <= spread:
            a, b = map(float, find_ab_params(spread, md))
            print(f"{spread}\t{md}\t{a!r}\t{b!r}")
