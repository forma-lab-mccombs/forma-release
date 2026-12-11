# Copyright 2026 The University of Texas at Austin.
#
# Licensed under The University of Texas at Austin Research License, Version
# 1.1 ("License"). You MAY NOT use this file except in compliance with the
# License.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, AND THE
# UNIVERSITY OF TEXAS AT AUSTIN EXPRESSLY DISCLAIMS ANY AND ALL WARRANTIES
# CONCERNING THIS SOFTWARE AND DOCUMENTATION, INCLUDING ANY WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR ANY PARTICULAR PURPOSE, NON-INFRINGEMENT AND
# WARRANTIES OF PERFORMANCE, AND ANY WARRANTY THAT MIGHT OTHERWISE ARISE FROM
# COURSE OF DEALING OR USAGE OF TRADE. NO WARRANTY IS EITHER EXPRESS OR IMPLIED
# WITH RESPECT TO THE USE OF THE SOFTWARE OR DOCUMENTATION. Under no
# circumstances shall The University of Texas at Austin be liable for
# incidental, special, indirect, direct or consequential damages or loss of
# profits, interruption of business, or related expenses which may arise from
# use of Software or Documentation, including but not limited to those
# resulting from defects in Software and/or Documentation, or loss or
# inaccuracy of data of any kind.
#
# See the License for the specific language governing permissions and
# limitations under this License.

"""Share of Chronos-2 cells with a degenerate (near-zero) Gaussian-surrogate sigma,
measured on a pool's exact common sample.

Backs the paper's "degenerate zero-width intervals on flat contexts (~x% of
cells) admit no usable log score even under a 1e-4 scale floor" (results.tex,
Panel C prose; appendix_model_body.tex, Chronos-2 paragraph), committed as
results_panels/full_sample_likelihood/chronos_raw_calibration/
degenerate_sigma_share.csv. "Degenerate" is sigma <= 1e-4, the evaluate.py
--sigma-floor default, i.e. the cells where the floor binds. chronos_ts.py logs
the same threshold at predict time, but over every emitted cell; the paper
number is over the scored sample.

The common sample is rebuilt from the pool's eval caches
(forma.scoring.eval_cache): a cell is in it iff every pool member's cached
residual is finite, which is how evaluate.py defines it. Pass --expected-n (the
pool's n_complete_rows) to assert the reconstruction matches. Caches must be
fresh (forecast fingerprint equal to the file's) and share one truth/grid, or
the script refuses, as evaluate.py would; run
`python -m forma.scoring.evaluate --exp_dir <pool> --splits test` first to
build them.

Reads only the memmapped caches (~2.5 GB per member), in chunks.

Usage (camera-ready likelihood pool, the paper number):
  python scripts/chronos_degenerate_share.py --pool <forecasts>/r14_lik_pool \
      --expected-n 379859933 \
      --out results/panels/full_sample_likelihood/chronos_raw_calibration/degenerate_sigma_share.csv

The CSV's `pool` column is the --pool directory's name (`r14_lik_pool` in the
committed file).
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from forma.scoring.eval_cache import cache_dir_for, file_fingerprint  # noqa: E402

CHRONOS = "chronos_raw__pf_full__test__predictions"
THRESHOLDS = (0.0, 1e-4, 1e-3)
CHUNK = 20_000_000


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", required=True, help="pool dir holding forecasts/*.parquet")
    ap.add_argument("--cache-root", default=None,
                    help="eval-cache root if not <pool>/forecasts/eval_cache")
    ap.add_argument("--expected-n", type=int, default=None,
                    help="assert the rebuilt common sample has this many cells")
    ap.add_argument("--out", default=None, help="write a one-row CSV here")
    args = ap.parse_args()

    fdir = Path(args.pool) / "forecasts"
    forecasts = sorted(fdir.glob("*__test__predictions.parquet"))
    if not any(f.stem == CHRONOS for f in forecasts):
        sys.exit(f"{CHRONOS}.parquet is not in {fdir}")

    caches, sig_chron, sig_ref = {}, None, None
    for f in forecasts:
        d = cache_dir_for(f, args.cache_root)
        meta_path = d / "meta.json"
        if not meta_path.exists():
            sys.exit(f"no eval cache for {f.name} at {d}; run forma.scoring.evaluate on the pool first")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("forecast") != file_fingerprint(f):
            sys.exit(f"stale eval cache for {f.name} (forecast fingerprint differs)")
        sig = (json.dumps(meta.get("truth"), sort_keys=True), json.dumps(meta.get("grid"), sort_keys=True))
        if sig_ref is None:
            sig_ref = sig
        elif sig != sig_ref:
            sys.exit(f"eval cache for {f.name} was built against a different truth/grid")
        caches[f.stem] = np.load(d / "residual.npy", mmap_mode="r")
        if f.stem == CHRONOS:
            if not meta.get("has_sigma"):
                sys.exit("the chronos cache has no sigma")
            sig_chron = np.load(d / "sigma.npy", mmap_mode="r")

    n_cells = caches[CHRONOS].shape[0]
    n_common = 0
    counts = {t: 0 for t in THRESHOLDS}
    for s in range(0, n_cells, CHUNK):
        e = min(s + CHUNK, n_cells)
        m = np.ones(e - s, dtype=bool)
        for a in caches.values():
            m &= np.isfinite(a[s:e])
        sg = np.asarray(sig_chron[s:e], dtype=np.float64)
        n_common += int(m.sum())
        for t in THRESHOLDS:
            counts[t] += int((m & (sg <= t)).sum())

    print(f"{args.pool}: {len(caches)} members, common sample {n_common:,} cells")
    if args.expected_n is not None and n_common != args.expected_n:
        sys.exit(f"common sample {n_common:,} != expected {args.expected_n:,}")
    for t in THRESHOLDS:
        print(f"  chronos sigma <= {t:g}: {counts[t]:,} cells = {100 * counts[t] / n_common:.4f}%")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["pool", "n_members", "n_common",
                        "n_sigma_eq_0", "n_sigma_le_1e-4", "n_sigma_le_1e-3",
                        "pct_sigma_eq_0", "pct_sigma_le_1e-4", "pct_sigma_le_1e-3"])
            w.writerow([Path(args.pool).name, len(caches), n_common,
                        counts[0.0], counts[1e-4], counts[1e-3],
                        f"{100 * counts[0.0] / n_common:.4f}",
                        f"{100 * counts[1e-4] / n_common:.4f}",
                        f"{100 * counts[1e-3] / n_common:.4f}"])
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
