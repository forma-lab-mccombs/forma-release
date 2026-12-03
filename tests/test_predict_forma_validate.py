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

"""`predict_forma.py --validate` must check the forecast it just wrote.

It used to validate ``sorted(glob(...))[-1]``, which in a shared output dir can be
another seed's file or the materialized mixture. Data-free: the parquets are
empty placeholders, nothing is read.
"""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("lightning")

_SPEC = importlib.util.spec_from_file_location(
    "predict_forma", Path(__file__).resolve().parents[1] / "scripts" / "predict_forma.py")
pf = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pf)

CONFIG = {"seed": 61, "inference": {"seed_in_forecast_name": True}}


def _touch(d: Path, *names):
    for n in names:
        (d / n).write_bytes(b"")


def test_picks_this_seeds_file_not_the_last_in_sort_order(tmp_path):
    _touch(tmp_path,
           "forma_fgrid__pf_full__60__test__predictions.parquet",
           "forma_fgrid__pf_full__61__test__predictions.parquet",
           "forma_fgrid__pf_full__64__test__predictions.parquet",
           "forma_fgrid__pf_full__test__predictions.parquet")  # the mixture
    got = pf.written_forecast_path(tmp_path, "forma_fgrid", "pf_full", CONFIG)
    assert got == tmp_path / "forma_fgrid__pf_full__61__test__predictions.parquet"


def test_unseeded_name_when_seed_token_is_off(tmp_path):
    _touch(tmp_path,
           "forma_fgrid__pf_full__61__test__predictions.parquet",
           "forma_fgrid__pf_full__test__predictions.parquet")
    got = pf.written_forecast_path(tmp_path, "forma_fgrid", "pf_full", {"seed": 61})
    assert got == tmp_path / "forma_fgrid__pf_full__test__predictions.parquet"


def test_another_seeds_file_does_not_stand_in_for_a_missing_one(tmp_path):
    _touch(tmp_path, "forma_fgrid__pf_full__60__test__predictions.parquet")
    with pytest.raises(SystemExit) as ei:
        pf.written_forecast_path(tmp_path, "forma_fgrid", "pf_full", CONFIG)
    assert "forma_fgrid__pf_full__61__test__predictions.parquet" in str(ei.value)
