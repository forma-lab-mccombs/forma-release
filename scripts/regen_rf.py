#!/usr/bin/env python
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

"""Seeded regeneration of the Random Forest benchmark forecast.

RF weights are unshippable (one forest per (target, horizon) = 78 x 20 = 1,560
forests, tens of GB), so the paper's "seeded regeneration scripts otherwise"
clause applies: this script retrains and writes the forecast parquet from the
shipped config (single seed 62, hyper-parameters CV'd on the 8-year val fold,
refit on train+val).

    python scripts/regen_rf.py

COST/VENUE: intended for a cuML (RAPIDS) GPU path; on CPU sklearn it is very slow.
Budget on the order of tens of GPU-hours. Falls back to sklearn automatically if
cuML is unavailable. Requires a canonical ProForma-20Q build at data/processed (the config's
`data.processed_dir`)
and the `[competitors]` extra installed.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main(argv=None) -> int:
    # No options: the parser exists so `--help` prints this usage instead of
    # starting a multi-hour training run.
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    cfg = REPO_ROOT / "configs" / "r14_random_forest.yaml"
    if not cfg.exists():
        sys.exit(f"ERROR: config not found: {cfg}")
    print("NOTE: Random Forest regeneration is GPU-oriented (cuML) and can take tens "
          "of hours; a CPU sklearn fallback is used automatically if cuML is absent.")
    cmd = [sys.executable, "-m", "forma.train", "--config", str(cfg),
           "--forecast-splits", "test"]
    print(" ".join(cmd))
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
