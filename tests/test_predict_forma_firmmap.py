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

"""predict_forma must find the build's id maps under the names the build writes.

`proforma20q build` writes `{firm,account,industry}_id_map__<suffix>.csv`
(upstream fix 8ab889c, #13); older layouts used the unsuffixed names, and builds
from before the fix wrote no firm map at all. The firm-map resolver must find the
suffixed map, fall back to the unsuffixed one, and otherwise fail with a route
forward, never a dead end. The account/industry cross-check must run against the
build's suffixed copies, in the build's own layout.
"""
import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "predict_forma", Path(__file__).resolve().parents[1] / "scripts" / "predict_forma.py")
pf = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pf)

# dataset_suffix(feature_set, dataset_tag) of the camera-ready configs.
SUFFIX = "pf_full__r14_node_optionD_indfe_val8"


def test_uses_the_build_copy_when_present(tmp_path):
    m = tmp_path / "firm_id_map.csv"
    m.write_text("firm_id_int,firm_id\n0,001004\n")
    assert pf._resolve_firm_map(tmp_path, None, None) == m


def test_uses_the_suffixed_build_copy(tmp_path):
    m = tmp_path / f"firm_id_map__{SUFFIX}.csv"
    m.write_text("firm_id_int,firm_id\n0,001004\n")
    assert pf._resolve_firm_map(tmp_path, None, None, SUFFIX) == m


def test_suffixed_copy_wins_over_the_unsuffixed_one(tmp_path):
    m = tmp_path / f"firm_id_map__{SUFFIX}.csv"
    m.write_text("firm_id_int,firm_id\n0,001004\n")
    (tmp_path / "firm_id_map.csv").write_text("firm_id_int,firm_id\n0,999999\n")
    assert pf._resolve_firm_map(tmp_path, None, None, SUFFIX) == m


def test_unsuffixed_copy_is_the_fallback(tmp_path):
    m = tmp_path / "firm_id_map.csv"
    m.write_text("firm_id_int,firm_id\n0,001004\n")
    assert pf._resolve_firm_map(tmp_path, None, None, SUFFIX) == m


def test_another_builds_suffixed_map_is_not_used(tmp_path):
    (tmp_path / "firm_id_map__pf_full__r13_node_optionD_indfe_val8.csv").write_text(
        "firm_id_int,firm_id\n0,001004\n")
    with pytest.raises(SystemExit):
        pf._resolve_firm_map(tmp_path, None, None, SUFFIX)


def test_explicit_map_wins(tmp_path):
    explicit = tmp_path / "elsewhere.csv"
    explicit.write_text("firm_id_int,firm_id\n0,001004\n")
    (tmp_path / "firm_id_map.csv").write_text("firm_id_int,firm_id\n0,999999\n")
    assert pf._resolve_firm_map(tmp_path, explicit, None) == explicit


def test_explicit_map_missing_is_reported(tmp_path):
    with pytest.raises(SystemExit) as ei:
        pf._resolve_firm_map(tmp_path, tmp_path / "nope.csv", None)
    assert "--firm-map not found" in str(ei.value)


def test_missing_map_explains_cause_and_both_remedies(tmp_path):
    with pytest.raises(SystemExit) as ei:
        pf._resolve_firm_map(tmp_path, None, None)
    msg = str(ei.value)
    assert "firm_id_map.csv" in msg
    assert "issue #13" in msg                      # why it is missing
    assert "--firm-map" in msg                     # remedy 1
    assert "--derive-firm-map-from-raw" in msg     # remedy 2


def test_missing_map_names_both_files_looked_for(tmp_path):
    with pytest.raises(SystemExit) as ei:
        pf._resolve_firm_map(tmp_path, None, None, SUFFIX)
    msg = str(ei.value)
    assert f"firm_id_map__{SUFFIX}.csv" in msg
    assert "firm_id_map.csv" in msg
    assert "discards" not in msg


def test_derivation_refuses_a_mismatched_raw_panel(tmp_path):
    """A raw panel from a different build must not silently mint wrong gvkeys."""
    pd = pytest.importorskip("pandas")
    # Raw panel with 2 firms -> ids {0, 1}.
    raw = tmp_path / "raw.parquet"
    pd.DataFrame({"gvkey": ["001004", "001013"]}).to_parquet(raw, engine="fastparquet")
    # Tuple view referencing id 7 -> inconsistent with a 2-firm map.
    pd.DataFrame({
        "firm_id": [0, 7], "account_id": [0, 0], "quarter": [0, 0],
        "value": [0.0, 0.0], "industry_id": [0, 0],
    }).to_parquet(tmp_path / "tuple_test__pf_full__tag.parquet", engine="fastparquet")

    with pytest.raises(SystemExit) as ei:
        pf._resolve_firm_map(tmp_path, None, raw)
    assert "does not match this build" in str(ei.value)
    assert not (tmp_path / "firm_id_map.csv").exists()  # nothing written on refusal


def test_derivation_writes_a_verified_map(tmp_path):
    pd = pytest.importorskip("pandas")
    raw = tmp_path / "raw.parquet"
    pd.DataFrame({"gvkey": ["001013", "001004", "001004"]}).to_parquet(
        raw, engine="fastparquet")
    pd.DataFrame({
        "firm_id": [0, 1], "account_id": [0, 0], "quarter": [0, 0],
        "value": [0.0, 0.0], "industry_id": [0, 0],
    }).to_parquet(tmp_path / "tuple_test__pf_full__tag.parquet", engine="fastparquet")

    out = pf._resolve_firm_map(tmp_path, None, raw)
    got = pd.read_csv(out, dtype={"firm_id": str})
    # build's rule: sorted unique gvkeys, enumerated from 0.
    assert list(got["firm_id"]) == ["001004", "001013"]
    assert list(got["firm_id_int"]) == [0, 1]


# -- account/industry cross-check against the build's own maps ------------------

def _shipped(name):
    pd = pytest.importorskip("pandas")
    return pd.read_csv(pf._shipped_metadata_dir() / f"{name}.csv")


def _fake_checkpoint(tmp_path):
    """Only the hyper-parameters _assert_id_maps reads; no weights."""
    torch = pytest.importorskip("torch")
    ckpt = tmp_path / "forma_gaussian_seed60.ckpt"
    torch.save({"hyper_parameters": {
        "num_account_types": len(_shipped("account_id_map")),
        "num_industries": len(_shipped("industry_id_map"))}}, ckpt)
    return ckpt


def _write_build_maps(build, acc, ind):
    """The maps in the layout proforma-20q's write_id_maps uses: suffixed name, id
    column first, and an is_reference_level column on the industry map."""
    build.mkdir(exist_ok=True)
    acc[["account_id", "account_name"]].to_csv(
        build / f"account_id_map__{SUFFIX}.csv", index=False)
    ind = ind[["industry_id", "industry_name"]].assign(is_reference_level=False)
    ind.to_csv(build / f"industry_id_map__{SUFFIX}.csv", index=False)


def test_build_maps_in_the_builds_layout_pass(tmp_path, capsys):
    """A real build's account map is a prefix of the shipped one (the shipped map
    has extra embedding rows); that and the layout differences are not errors."""
    acc, ind = _shipped("account_id_map"), _shipped("industry_id_map")
    build = tmp_path / "build"
    _write_build_maps(build, acc.iloc[:-3], ind)
    pf._assert_id_maps(_fake_checkpoint(tmp_path), build, SUFFIX)
    out = capsys.readouterr().out
    assert f"account_id_map__{SUFFIX}.csv" in out and f"industry_id_map__{SUFFIX}.csv" in out


@pytest.mark.parametrize("which", ["account_id_map", "industry_id_map"])
def test_permuted_suffixed_build_map_aborts(tmp_path, which):
    """The cross-check fires on the suffixed names the build writes."""
    acc, ind = _shipped("account_id_map"), _shipped("industry_id_map")
    name_col = "account_name" if which == "account_id_map" else "industry_name"
    bad = (acc if which == "account_id_map" else ind).copy()
    bad.loc[[0, 1], name_col] = bad.loc[[1, 0], name_col].to_numpy()  # swap two ids
    build = tmp_path / "build"
    if which == "account_id_map":
        _write_build_maps(build, bad, ind)
    else:
        _write_build_maps(build, acc, bad)
    with pytest.raises(SystemExit) as ei:
        pf._assert_id_maps(_fake_checkpoint(tmp_path), build, SUFFIX)
    assert f"{which}__{SUFFIX}.csv" in str(ei.value)
    assert "silently corrupted" in str(ei.value)


def test_build_map_with_an_id_the_shipped_map_lacks_aborts(tmp_path):
    pd = pytest.importorskip("pandas")
    acc, ind = _shipped("account_id_map"), _shipped("industry_id_map")
    extra = acc.iloc[[0]].assign(account_id=len(acc), account_name="notanaccount")
    build = tmp_path / "build"
    _write_build_maps(build, pd.concat([acc, extra]), ind)
    with pytest.raises(SystemExit):
        pf._assert_id_maps(_fake_checkpoint(tmp_path), build, SUFFIX)
