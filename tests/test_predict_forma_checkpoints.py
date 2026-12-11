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

"""`predict_forma.py --family` must find the checkpoints under their Hub names.

The Hugging Face repo publishes ``checkpoints/forma_gaussian_seed{60..64}.ckpt``
(family forma_fgrid) and ``checkpoints/forma_laplace_seed{60..64}.ckpt`` (family
forma_lap05_fgrid); the script used to look only for ``{family}_seed{seed}.ckpt``,
so a reviewer who downloaded the weights as documented could not run it. That
legacy name is also how the paper-submission-release checkpoints were named, so a file
found only under it is refused unless ``--allow-legacy-checkpoint-names`` is
passed: an upgraded paper-submission-release checkout must not silently run submission
weights with camera-ready configs. The paper-submission release on the Hub used the
camera-ready names too, so the resolved file is also identified by its sha256
against the published submission/camera-ready sets. Data-free: the checkpoint files are small
placeholders whose digests the tests patch into those sets; nothing is loaded.
"""
import hashlib
import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "predict_forma", Path(__file__).resolve().parents[1] / "scripts" / "predict_forma.py")
pf = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pf)


def test_every_family_has_a_hub_name_and_a_density():
    assert set(pf.HUB_CHECKPOINTS) == set(pf.FAMILIES) == set(pf.FAMILY_DENSITY)
    assert pf.HUB_CHECKPOINTS["forma_fgrid"].format(seed=60) == "forma_gaussian_seed60.ckpt"
    assert pf.HUB_CHECKPOINTS["forma_lap05_fgrid"].format(seed=64) == "forma_laplace_seed64.ckpt"


@pytest.mark.parametrize("family,hub", [("forma_fgrid", "forma_gaussian_seed61.ckpt"),
                                        ("forma_lap05_fgrid", "forma_laplace_seed61.ckpt")])
def test_hub_name_is_found(tmp_path, family, hub):
    (tmp_path / hub).write_bytes(b"")
    assert pf.resolve_checkpoint(tmp_path, family, 61) == tmp_path / hub


def test_hub_name_wins_over_the_legacy_name(tmp_path):
    (tmp_path / "forma_gaussian_seed60.ckpt").write_bytes(b"")
    (tmp_path / "forma_fgrid_seed60.ckpt").write_bytes(b"")
    assert pf.resolve_checkpoint(tmp_path, "forma_fgrid", 60) == tmp_path / "forma_gaussian_seed60.ckpt"


def test_hub_layout_nested_one_level_is_found(tmp_path):
    """`hf download --include "checkpoints/*" --local-dir checkpoints` nests the files."""
    nested = tmp_path / "checkpoints"
    nested.mkdir()
    (nested / "forma_laplace_seed62.ckpt").write_bytes(b"")
    assert pf.resolve_checkpoint(tmp_path, "forma_lap05_fgrid", 62) == nested / "forma_laplace_seed62.ckpt"


def test_legacy_name_is_not_a_default_candidate():
    for family in pf.FAMILIES:
        names = [c.name for c in pf.checkpoint_candidates(Path("ck"), family, 60)]
        assert f"{family}_seed60.ckpt" not in names
        assert f"{family}_seed60.ckpt" in [
            c.name for c in pf.checkpoint_candidates(Path("ck"), family, 60, allow_legacy=True)]


def test_legacy_name_alone_is_refused_as_possibly_submission(tmp_path):
    (tmp_path / "forma_lap05_fgrid_seed63.ckpt").write_bytes(b"")
    with pytest.raises(SystemExit) as ei:
        pf.resolve_checkpoint(tmp_path, "forma_lap05_fgrid", 63)
    msg = str(ei.value.code)
    assert "forma_lap05_fgrid_seed63.ckpt" in msg
    assert "submission" in msg
    assert "forma_laplace_seed63.ckpt" in msg        # the Hub name to fetch
    assert "hf download" in msg
    assert "--allow-legacy-checkpoint-names" in msg  # the explicit opt-in


def test_legacy_name_with_opt_in_is_used_with_a_warning(tmp_path, capsys):
    (tmp_path / "forma_lap05_fgrid_seed63.ckpt").write_bytes(b"")
    got = pf.resolve_checkpoint(tmp_path, "forma_lap05_fgrid", 63, allow_legacy=True)
    assert got == tmp_path / "forma_lap05_fgrid_seed63.ckpt"
    err = capsys.readouterr().err
    assert "WARNING" in err and "submission" in err


def test_opt_in_still_prefers_the_hub_name_silently(tmp_path, capsys):
    (tmp_path / "forma_gaussian_seed60.ckpt").write_bytes(b"")
    (tmp_path / "forma_fgrid_seed60.ckpt").write_bytes(b"")
    got = pf.resolve_checkpoint(tmp_path, "forma_fgrid", 60, allow_legacy=True)
    assert got == tmp_path / "forma_gaussian_seed60.ckpt"
    assert "WARNING" not in capsys.readouterr().err


def test_missing_checkpoint_lists_every_name_tried(tmp_path):
    with pytest.raises(SystemExit) as ei:
        pf.resolve_checkpoint(tmp_path, "forma_fgrid", 64)
    msg = str(ei.value.code)
    assert "forma_gaussian_seed64.ckpt" in msg
    assert str(tmp_path / "checkpoints" / "forma_gaussian_seed64.ckpt") in msg
    assert "hf download" in msg


# ── content check: paper-submission weights sit under the camera-ready Hub names ─────

def _fake_digests(monkeypatch, r13, r14):
    """Point the known-digest sets at fake files' contents: {hub name: bytes}."""
    monkeypatch.setattr(pf, "R13_CHECKPOINT_SHA256",
                        {n: hashlib.sha256(b).hexdigest() for n, b in r13.items()})
    monkeypatch.setattr(pf, "R14_CHECKPOINT_SHA256",
                        {n: hashlib.sha256(b).hexdigest() for n, b in r14.items()})


def test_known_digests_cover_every_hub_name_once():
    names = {pf.HUB_CHECKPOINTS[f].format(seed=s) for f in pf.FAMILIES for s in pf.SEEDS}
    assert set(pf.R13_CHECKPOINT_SHA256) == set(pf.R14_CHECKPOINT_SHA256) == names
    digests = list(pf.R13_CHECKPOINT_SHA256.values()) + list(pf.R14_CHECKPOINT_SHA256.values())
    assert len(set(digests)) == 20 and all(len(d) == 64 for d in digests)


def test_submission_weights_under_the_hub_name_are_refused(tmp_path, monkeypatch):
    _fake_digests(monkeypatch, r13={"forma_gaussian_seed60.ckpt": b"r13 weights"},
                  r14={"forma_gaussian_seed60.ckpt": b"r14 weights"})
    ckpt = tmp_path / "forma_gaussian_seed60.ckpt"
    ckpt.write_bytes(b"r13 weights")
    assert pf.resolve_checkpoint(tmp_path, "forma_fgrid", 60) == ckpt   # the name passes
    with pytest.raises(SystemExit) as ei:
        pf.check_checkpoint_content(ckpt, "forma_fgrid", 60)
    msg = str(ei.value.code)
    assert "submission" in msg and hashlib.sha256(b"r13 weights").hexdigest() in msg
    assert "hf download" in msg and "--allow-r13-checkpoints" in msg


def test_submission_weights_with_opt_in_are_used_with_a_warning(tmp_path, monkeypatch, capsys):
    _fake_digests(monkeypatch, r13={"forma_laplace_seed62.ckpt": b"r13"}, r14={})
    ckpt = tmp_path / "forma_laplace_seed62.ckpt"
    ckpt.write_bytes(b"r13")
    pf.check_checkpoint_content(ckpt, "forma_lap05_fgrid", 62, allow_r13=True)
    err = capsys.readouterr().err
    assert "WARNING" in err and "submission" in err


def test_submission_weights_under_the_legacy_name_are_refused_even_with_its_opt_in(tmp_path, monkeypatch):
    """--allow-legacy-checkpoint-names accepts the name; the content check still runs."""
    _fake_digests(monkeypatch, r13={"forma_laplace_seed63.ckpt": b"r13"}, r14={})
    (tmp_path / "forma_lap05_fgrid_seed63.ckpt").write_bytes(b"r13")
    ckpt = pf.resolve_checkpoint(tmp_path, "forma_lap05_fgrid", 63, allow_legacy=True)
    with pytest.raises(SystemExit):
        pf.check_checkpoint_content(ckpt, "forma_lap05_fgrid", 63)


def test_camera_ready_weights_pass_silently(tmp_path, monkeypatch, capsys):
    _fake_digests(monkeypatch, r13={"forma_gaussian_seed61.ckpt": b"r13"},
                  r14={"forma_gaussian_seed61.ckpt": b"r14"})
    ckpt = tmp_path / "forma_gaussian_seed61.ckpt"
    ckpt.write_bytes(b"r14")
    pf.check_checkpoint_content(ckpt, "forma_fgrid", 61)
    assert capsys.readouterr().err == ""


def test_another_camera_ready_checkpoint_under_this_name_is_refused(tmp_path, monkeypatch):
    _fake_digests(monkeypatch, r13={}, r14={"forma_gaussian_seed61.ckpt": b"g61",
                                            "forma_laplace_seed61.ckpt": b"l61"})
    ckpt = tmp_path / "forma_gaussian_seed61.ckpt"
    ckpt.write_bytes(b"l61")
    with pytest.raises(SystemExit) as ei:
        pf.check_checkpoint_content(ckpt, "forma_fgrid", 61)
    assert "forma_laplace_seed61.ckpt" in str(ei.value.code)


def test_unknown_weights_are_used_with_a_warning(tmp_path, monkeypatch, capsys):
    _fake_digests(monkeypatch, r13={"forma_gaussian_seed64.ckpt": b"r13"},
                  r14={"forma_gaussian_seed64.ckpt": b"r14"})
    ckpt = tmp_path / "forma_gaussian_seed64.ckpt"
    ckpt.write_bytes(b"a local re-train")
    pf.check_checkpoint_content(ckpt, "forma_fgrid", 64)
    err = capsys.readouterr().err
    assert "WARNING" in err and "matches no published checkpoint" in err
    assert hashlib.sha256(b"a local re-train").hexdigest() in err
