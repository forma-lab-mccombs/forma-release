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

"""Forma inference: checkpoint -> per-seed forecast parquet (ProForma-20Q schema).

Reuses the exact, paper-validated inference path (``forma.train.generate_predictions``)
so the forecasts reproduce the published Table 1 numbers bit-for-bit. On top of it
this script enforces the checkpoint<->id-map contract that silent-corruption depends
on, and takes its tuple/reg-stats inputs from a ProForma-20Q build directory.

The trained checkpoints are NOT in this repository; they are published on the
Hugging Face Hub under separate licence terms (see README, "Getting the
weights"). Fetch them into ``checkpoints/`` -- the default ``--checkpoints-dir``
-- with::

    hf download forma-lab-mccombs/forma --include "checkpoints/*" --local-dir .

The Hub names the checkpoints by density, not by forecast family:
``checkpoints/forma_gaussian_seed{60..64}.ckpt`` (family ``forma_fgrid``) and
``checkpoints/forma_laplace_seed{60..64}.ckpt`` (family ``forma_lap05_fgrid``).
``--family`` looks only for those names (see ``resolve_checkpoint``). The older
``{family}_seed{seed}.ckpt`` name is how the paper-submission-release checkpoints
were named, so a file found only under it is refused; pass
``--allow-legacy-checkpoint-names`` to use it anyway.

A name proves nothing on its own: the paper-submission release's Hub revision (the
``r13`` tag) published its weights under the same
``forma_{gaussian,laplace}_seed*.ckpt`` names, so paper-submission weights downloaded
earlier sit exactly where ``--family`` looks. ``--family`` therefore
also hashes each resolved checkpoint (see ``check_checkpoint_content``): one
whose sha256 is a published paper-submission checkpoint's is refused (override:
``--allow-r13-checkpoints``), and one that matches no published checkpoint is
used with a warning on stderr.

Typical use (one seed):

    python scripts/predict_forma.py \
        --config configs/r14_forma_fgrid_seed60.yaml \
        --checkpoint checkpoints/forma_gaussian_seed60.ckpt \
        --data-dir /path/to/proforma20q/data/processed \
        --out results/forecasts

Whole family (5 seeds -> per-seed parquets):

    python scripts/predict_forma.py --family forma_fgrid \
        --data-dir /path/to/proforma20q/data/processed --out results/forecasts

then materialize the 5-seed mixture (``--expect-family laplace`` for
``forma_lap05_fgrid``):

    python scripts/materialize_seed_mixture.py --src results/forecasts \
        --dest results/mixtures \
        --arm "forma_fgrid__pf_full__*__test__predictions.parquet" \
        --expect-seeds 5 --expect-family gaussian

The ProForma-20Q build directory must be the canonical build
(``proforma20q build`` against the frozen canonical regularization stats): it
supplies ``tuple_test``, ``regularization_stats__*`` and the id maps
``{firm,account,industry}_id_map__<suffix>.csv`` (``<suffix>`` =
``{feature_set}__{dataset_tag}`` from the config; the unsuffixed
``*_id_map.csv`` is the fallback). The firm map is read from there; a build
from before upstream proforma-20q fix 8ab889c (issue #13) has none, so pass
``--firm-map`` or ``--derive-firm-map-from-raw``. The account/industry id maps
are taken from THIS repo (they are coupled to the trained checkpoints, see
below); the build's copies are only cross-checked against them.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def _shipped_metadata_dir() -> Path:
    """Directory holding the checkpoint-coupled account/industry id maps.

    Prefers the installed package data (``forma/metadata``); falls back to the
    source tree so the script also runs from a plain checkout.
    """
    try:
        from importlib.resources import files
        cand = Path(str(files("forma"))) / "metadata"
        if (cand / "account_id_map.csv").exists():
            return cand
    except Exception:
        pass
    return REPO_ROOT / "src" / "forma" / "metadata"


def _read_id_map(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _build_id_map(data_dir: Path, name: str, suffix: str | None) -> Path:
    """The build's ``{name}`` id map: ``{name}__{suffix}.csv`` as proforma-20q
    writes it (upstream fix 8ab889c, issue #13), else the unsuffixed
    ``{name}.csv`` of older layouts. Returns the suffixed path when neither
    exists (the unsuffixed one when no suffix is known)."""
    plain = data_dir / f"{name}.csv"
    if not suffix:
        return plain
    suffixed = data_dir / f"{name}__{suffix}.csv"
    return plain if not suffixed.exists() and plain.exists() else suffixed


def _ids_agree(built: pd.DataFrame, shipped: pd.DataFrame, id_col: str, name_col: str) -> bool:
    """True when every (id, name) pair the build assigns is the shipped one.

    Compares content, not layout: the build writes the id column first and its
    industry map carries an extra ``is_reference_level`` column. The shipped
    account map may also be longer than a build's (embedding rows the build's
    feature set does not use); only a disagreement on an id the build uses
    corrupts forecasts."""
    if not {id_col, name_col} <= set(built.columns):
        return False
    m = built[[id_col, name_col]].merge(shipped[[id_col, name_col]], on=id_col,
                                        how="left", suffixes=("", "_shipped"))
    shipped_name = m[f"{name_col}_shipped"]
    return bool((shipped_name.notna()
                 & (m[name_col].astype(str) == shipped_name.astype(str))).all())


def _assert_id_maps(checkpoint: Path, data_dir: Path,
                    suffix: str | None = None) -> tuple[Path, Path]:
    """Enforce the checkpoint<->id-map contract (the most dangerous failure mode).

    The account/industry categorical->embedding-index maps are baked into the
    trained embeddings. If inference uses a *different* ordering (e.g. one a
    fresh build derived from data ordering), every forecast is silently wrong --
    no error, plausible-looking numbers. So we:

      (a) verify the shipped maps' sizes equal the checkpoint's embedding dims;
      (b) if the build directory carries its own maps (``*_id_map__<suffix>.csv``,
          else ``*_id_map.csv``), verify every id they assign maps to the same
          name in the shipped ones and abort otherwise.

    Returns the (account_map, industry_map) paths to USE for inference: always
    the shipped ones.
    """
    meta = _shipped_metadata_dir()
    acc_path = meta / "account_id_map.csv"
    ind_path = meta / "industry_id_map.csv"
    for p in (acc_path, ind_path):
        if not p.exists():
            sys.exit(f"ERROR: shipped id map missing: {p}")

    acc = _read_id_map(acc_path)
    ind = _read_id_map(ind_path)

    hp = torch.load(checkpoint, map_location="cpu", weights_only=False).get("hyper_parameters", {})
    n_acc_ckpt = int(hp.get("num_account_types", -1))
    n_ind_ckpt = int(hp.get("num_industries", -1))

    if n_acc_ckpt != -1 and len(acc) != n_acc_ckpt:
        sys.exit(
            f"ERROR: account map has {len(acc)} entries but checkpoint expects "
            f"num_account_types={n_acc_ckpt}. The shipped map does not match this "
            f"checkpoint's embedding dimension."
        )
    if n_ind_ckpt != -1 and len(ind) != n_ind_ckpt:
        sys.exit(
            f"ERROR: industry map has {len(ind)} entries but checkpoint expects "
            f"num_industries={n_ind_ckpt}."
        )

    # (b) A build that derived a different ordering would corrupt every forecast.
    checked = []
    for name, shipped, id_col, name_col in (
            ("account_id_map", acc, "account_id", "account_name"),
            ("industry_id_map", ind, "industry_id", "industry_name")):
        build_copy = _build_id_map(data_dir, name, suffix)
        if build_copy.exists():
            built = _read_id_map(build_copy)
            if not _ids_agree(built, shipped, id_col, name_col):
                sys.exit(
                    f"ERROR: {build_copy} differs from the shipped {name}.csv. The build "
                    f"produced a different categorical->index ordering than the one the "
                    f"checkpoints were trained under; forecasts would be silently corrupted. "
                    f"Rebuild against the canonical maps, or remove the build copy so the "
                    f"shipped map is used."
                )
            checked.append(build_copy.name)

    print(f"  id-map contract OK: {len(acc)} accounts, {len(ind)} industries "
          f"(match checkpoint: acc={n_acc_ckpt}, ind={n_ind_ckpt}); build maps checked: "
          f"{', '.join(checked) if checked else 'none found'}.")
    return acc_path, ind_path


def _derive_firm_map(raw_path: Path, data_dir: Path) -> Path:
    """Reconstruct ``firm_id_map.csv`` using the build's own rule, then verify it.

    Current ``proforma20q build`` writes ``firm_id_map__<suffix>.csv``. A build
    from before upstream fix 8ab889c (issue #13) computed the map and discarded
    it, which leaves the tuple view's integer ``firm_id`` unmappable to the gvkey
    strings the submission schema requires. The rule is deterministic --
    ``{gvkey: i for i, gvkey in enumerate(sorted(unique gvkeys))}`` over the raw
    panel -- so it can be rebuilt exactly.

    Deriving identifiers is exactly the kind of step that fails silently, so the
    result is checked against the tuple view before it is used: every integer id
    present in ``tuple_test`` must fall inside the derived map. A mismatch means
    the raw panel is not the one this build came from, and we refuse rather than
    emit forecasts under wrong firm identifiers.
    """
    import pandas as pd

    if not raw_path.exists():
        sys.exit(f"ERROR: raw panel not found: {raw_path}")
    print(f"  deriving firm_id_map from {raw_path.name} (upstream issue #13) ...")
    raw = pd.read_parquet(raw_path, columns=["gvkey"], engine="fastparquet")
    gvkeys = sorted(raw["gvkey"].astype(str).unique())
    out = pd.DataFrame({"firm_id_int": range(len(gvkeys)), "firm_id": gvkeys})

    tuples = sorted(data_dir.glob("tuple_test__*.parquet"))
    if tuples:
        from fastparquet import ParquetFile
        pf = ParquetFile(str(tuples[0]))
        seen_max = -1
        for chunk in pf.iter_row_groups(columns=["firm_id"]):
            seen_max = max(seen_max, int(chunk["firm_id"].max()))
        if seen_max >= len(out):
            sys.exit(
                f"ERROR: derived firm map has {len(out):,} entries but "
                f"{tuples[0].name} references id {seen_max:,}. The raw panel does "
                f"not match this build, so the mapping would assign wrong gvkeys. "
                f"Point --derive-firm-map-from-raw at the panel this build used."
            )
        print(f"  verified: {len(out):,} firms cover tuple ids 0..{seen_max:,}")
    else:
        print("  WARNING: no tuple_test found to verify the derived map against.")

    dest = data_dir / "firm_id_map.csv"
    try:
        out.to_csv(dest, index=False)
    except OSError as e:
        sys.exit(f"ERROR: could not write {dest} ({e}). Supply --firm-map instead.")
    print(f"  wrote {dest}")
    return dest


def _resolve_firm_map(data_dir: Path, explicit: Path | None,
                      derive_from_raw: Path | None, suffix: str | None = None) -> Path:
    """Locate the int->gvkey map, with an actionable message when it is absent.

    Order: ``--firm-map``, the build's ``firm_id_map__<suffix>.csv``, its
    unsuffixed ``firm_id_map.csv``, then ``--derive-firm-map-from-raw``."""
    if explicit is not None:
        if not explicit.exists():
            sys.exit(f"ERROR: --firm-map not found: {explicit}")
        return explicit
    existing = _build_id_map(data_dir, "firm_id_map", suffix)
    if existing.exists():
        return existing
    if derive_from_raw is not None:
        return _derive_firm_map(derive_from_raw, data_dir)
    looked = [existing.name] + (["firm_id_map.csv"] if existing.name != "firm_id_map.csv" else [])
    sys.exit(
        f"ERROR: no firm id map in {data_dir} (looked for {' and '.join(looked)}).\n"
        f"`proforma20q build` writes firm_id_map__<suffix>.csv, but a build from "
        f"before its fix for upstream issue #13 (proforma-20q 8ab889c) does not, "
        f"and without the map the tuple view's integer firm ids cannot be turned "
        f"into the gvkey strings a submission needs. Check that --data-dir and the "
        f"config's dataset_tag match the build, rebuild with the pinned companion, or:\n"
        f"  * pass --firm-map <path> if you already have one, or\n"
        f"  * pass --derive-firm-map-from-raw <compustat panel>.parquet to "
        f"rebuild it (verified against the tuple view before use)."
    )


def predict_one(config_path: Path, checkpoint: Path, data_dir: Path, out_dir: Path,
                validate: bool, firm_map: Path | None = None,
                derive_firm_map_from_raw: Path | None = None) -> Path:
    from forma.data.config_utils import dataset_suffix
    from forma.train import create_data_module, generate_predictions, load_config
    from forma.models.forma import FormaModel

    if not checkpoint.exists():
        sys.exit(f"ERROR: checkpoint not found: {checkpoint}")
    if not data_dir.exists():
        sys.exit(f"ERROR: --data-dir not found: {data_dir}. Run `proforma20q build` first.")

    config = load_config(str(config_path))
    dcfg = config.setdefault("data", {})
    # The build's id maps carry the same suffix as its tuple/reg-stats files.
    suffix = dataset_suffix(dcfg.get("feature_set", "core"), dcfg.get("dataset_tag"))

    acc_path, ind_path = _assert_id_maps(checkpoint, data_dir, suffix)

    firm_map_path = _resolve_firm_map(data_dir, firm_map, derive_firm_map_from_raw, suffix)

    dcfg["processed_dir"] = str(data_dir)
    # The id-map paths go on the data module below, NOT into the config:
    # resolve_id_map_path confines `data.*_id_map_path` to processed_dir (the
    # build's own maps), while inference deliberately uses the checkpoint-coupled
    # maps shipped in this package and possibly an external --firm-map.
    for key in ("account_map_path", "account_id_map_path",
                "industry_id_map_path", "firm_id_map_path"):
        dcfg.pop(key, None)
    dcfg["identities_path"] = str(REPO_ROOT / "configs" / "identities.json")
    config["forecast_splits"] = ["test"]
    # generate_predictions writes its "latest" copy to results_dir; point it at
    # --out (the configs' own results_dir would send it elsewhere).
    config["results_dir"] = str(out_dir)

    # Build the data module, then pin the SHIPPED account/industry maps and the
    # resolved firm map on it (create_data_module would derive them from the
    # build dir). generate_predictions decodes ids with these same attributes.
    dm = create_data_module("forma", dcfg)
    dm.account_map_path = acc_path
    dm.industry_id_map_path = str(ind_path)
    dm.firm_id_map_path = firm_map_path

    model = FormaModel.load_from_checkpoint(str(checkpoint), map_location="cpu")
    forecast_name = config.get("models", {}).get("forma", {}).get("forecast_name", "forma")
    model.model_name = str(forecast_name)

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  inference: {forecast_name} seed={config.get('seed')} "
          f"fp32={config.get('inference', {}).get('fp32')} -> {out_dir}")
    generate_predictions(model, dm, config, exp_dir=out_dir)

    fpath = written_forecast_path(out_dir, str(forecast_name), dm.feature_set, config)
    print(f"  wrote {fpath.name}")
    side = fpath.with_name(f"{fpath.stem}.nll.json")
    if side.exists():
        print(f"  density sidecar: {side.name} ({side.read_text().strip()})")

    if validate:
        _validate(fpath)
    return fpath


def written_forecast_path(out_dir: Path, forecast_name: str, feature_set: str,
                          config: dict) -> Path:
    """The test forecast ``generate_predictions`` just wrote under ``out_dir``.

    Built from the exact name it writes (seed-aware 5-token name when
    ``inference.seed_in_forecast_name`` is set), not globbed: a glob could pick
    another seed's file or the materialized mixture."""
    from forma.train import _forecast_filename
    seed = (int(config.get("seed") or 0)
            if config.get("inference", {}).get("seed_in_forecast_name", False) else None)
    fpath = out_dir / _forecast_filename(forecast_name, feature_set, "test", seed)
    if not fpath.exists():
        sys.exit(f"ERROR: expected forecast parquet not produced: {fpath}")
    return fpath


def _validate(fpath: Path) -> None:
    """Run `proforma20q validate` on a produced forecast (acceptance gate 14.3a)."""
    import subprocess
    from forma._deps import require_proforma20q
    require_proforma20q("--validate")
    print(f"  validating {fpath.name} against the ProForma-20Q schema ...")
    r = subprocess.run([sys.executable, "-m", "proforma20q.cli", "validate", str(fpath)],
                       capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        sys.exit(f"ERROR: `proforma20q validate` failed for {fpath.name}")


FAMILIES = {
    "forma_fgrid": "r14_forma_fgrid_seed{seed}.yaml",
    "forma_lap05_fgrid": "r14_forma_lap05_fgrid_seed{seed}.yaml",
}
SEEDS = [60, 61, 62, 63, 64]
# Checkpoint file names as published on the Hugging Face Hub (by density), per
# family, and the density each family's seeds carry (materializer gate).
HUB_CHECKPOINTS = {
    "forma_fgrid": "forma_gaussian_seed{seed}.ckpt",
    "forma_lap05_fgrid": "forma_laplace_seed{seed}.ckpt",
}
FAMILY_DENSITY = {"forma_fgrid": "gaussian", "forma_lap05_fgrid": "laplace"}


# sha256 of every checkpoint the Hub repo has published: the LFS object ids that
# HfApi().list_repo_tree("forma-lab-mccombs/forma", revision=..., recursive=True,
# expand=True) reports (each file's Hub page shows the same digest). Camera-ready = `main`.
# Submission = the `r13` tag; those ten blobs are every checkpoint the Hub served
# before the camera-ready upload, under the Hub names and, for a while, under the legacy
# {family}_seed{seed}.ckpt names too.
R14_CHECKPOINT_SHA256 = {
    "forma_gaussian_seed60.ckpt": "de1c4c28a46a91bf20e368e98beb425bd194cf85d8f3d1d8e0a19a3f6667b59f",
    "forma_gaussian_seed61.ckpt": "b774c1dc59aec4fef8b89e39c79cee5fc52e797372914fb23d9b806da8e7ba32",
    "forma_gaussian_seed62.ckpt": "d26aff9ff2a803e29445e3c753e911a317333faa4293254e1effe4a83a363fb8",
    "forma_gaussian_seed63.ckpt": "da4c43be724ac8a34094ed172df9765011396b24a9292ca4b84b1834e23e0662",
    "forma_gaussian_seed64.ckpt": "56361e2602af3527eca143254e778f5a88a66fd7a9499f8dfeb272a255eeea72",
    "forma_laplace_seed60.ckpt": "cc56203ac22487f02b2720e77250c054a94c277d1cd3a73498cbd36b21fbf542",
    "forma_laplace_seed61.ckpt": "355ec68f364f578007ac316e4e82089aff3bab2e64d97d5729aa2a7c38790244",
    "forma_laplace_seed62.ckpt": "f8c6d465d44b141b83f9dff0773ddd6a6fc7ff5ad7d29ebeca5f310a8f78a5e2",
    "forma_laplace_seed63.ckpt": "a1a447ab687631ab6903a73ecce8bb99e69cc2e3c2ddb9f3eca173939b7dcc11",
    "forma_laplace_seed64.ckpt": "ed94cb736c1dea20ab0e16313453e634ba1295511a610bb4500fc528cf07cea5",
}
R13_CHECKPOINT_SHA256 = {
    "forma_gaussian_seed60.ckpt": "b46afbf886535d7a0c82b98bbc3bd5070bdc860867c34c83cd5d67c7e270e628",
    "forma_gaussian_seed61.ckpt": "7ba43b11fd9194e4f7174f8b3a7f17f9f015c4d0b5af63df7a0fedfd5f0e7859",
    "forma_gaussian_seed62.ckpt": "47761c15e4e7e27ce41ea58f3c003610db335e3cb547f96783df285dbe5c32af",
    "forma_gaussian_seed63.ckpt": "04753c63405188e984ba58d8585130ccd1ba93b46189c04b4ce93af828c9beb6",
    "forma_gaussian_seed64.ckpt": "3e324c28d91a790e06166f119e7afd1567e5ee7e96a5e39338c178b89058b950",
    "forma_laplace_seed60.ckpt": "e28832c0bd73e733091cb74b11e53f0ead4b712d56911e98eb7fdee3056003f7",
    "forma_laplace_seed61.ckpt": "e98b0e3c2764e5b8cc85ee18f2ae3596f052ac25ffb9e562f9ae41ef07b741ac",
    "forma_laplace_seed62.ckpt": "5eba41cf8fb99bf0c1b569709c4a54ebf0106c9d3f874052310b6152d0e1b162",
    "forma_laplace_seed63.ckpt": "fea5339b103f70305c466be62fbac0f35590eb34f585f49d9e0d9387cbd8e51a",
    "forma_laplace_seed64.ckpt": "e67b6623d05d812c528c0cb61a84de24859ec8f78b5cf10cc44cd426d6e203d8",
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_checkpoint_content(path: Path, family: str, seed: int, allow_r13: bool = False) -> None:
    """Identify a resolved ``--family`` checkpoint by content, not by name.

    Exits if its sha256 is a published paper-submission checkpoint's (unless ``allow_r13``;
    then it warns) or another published camera-ready checkpoint's (a different seed or family
    copied under this name). Warns on stderr if it matches no published checkpoint
    (a local re-train, a re-saved file): it is used, but nothing vouches for it."""
    hub = HUB_CHECKPOINTS[family].format(seed=seed)
    digest = file_sha256(path)
    r13 = {d: n for n, d in R13_CHECKPOINT_SHA256.items()}
    r14 = {d: n for n, d in R14_CHECKPOINT_SHA256.items()}
    if digest in r13:
        what = (f"{path} is the paper-submission checkpoint {r13[digest]} (sha256 {digest}), which "
                f"is not valid against the camera-ready configs and statistics.")
        if allow_r13:
            print(f"WARNING: {what} Using it anyway (--allow-r13-checkpoints): every forecast "
                  f"it produces is wrong for the camera-ready build.", file=sys.stderr, flush=True)
            return
        sys.exit(
            f"ERROR: {what}\n"
            f"The paper-submission release on the Hub used the same file names as the camera-ready "
            f"one, so an earlier download sits under the name --family looks for. Fetch the "
            f"camera-ready weights with\n"
            f"  hf download forma-lab-mccombs/forma --include \"checkpoints/*\" --local-dir . "
            f"--force-download\n"
            f"or pass --allow-r13-checkpoints to run the paper-submission weights anyway."
        )
    if digest in r14:
        if r14[digest] != hub:
            sys.exit(f"ERROR: {path} is the camera-ready checkpoint {r14[digest]} "
                     f"(sha256 {digest}), "
                     f"not {hub}, which {family} seed {seed} needs.")
        return
    print(f"WARNING: {path} (sha256 {digest}) matches no published checkpoint, camera-ready or "
          f"submission. "
          f"It is used as is; check it against README's checkpoint inventory before "
          f"trusting its forecasts.", file=sys.stderr, flush=True)


def legacy_checkpoint_path(checkpoints_dir: Path, family: str, seed: int) -> Path:
    """``{family}_seed{seed}.ckpt``: how the paper-submission release named its
    checkpoints. A file under this name may hold paper-submission weights, which are not
    valid against the camera-ready configs and statistics."""
    return checkpoints_dir / f"{family}_seed{seed}.ckpt"


def checkpoint_candidates(checkpoints_dir: Path, family: str, seed: int,
                          allow_legacy: bool = False) -> list[Path]:
    """Where a family's seed checkpoint may live, in lookup order: the Hub name,
    then the Hub name one ``checkpoints/`` level down (``hf download --include
    "checkpoints/*" --local-dir checkpoints`` nests it there). The legacy
    ``{family}_seed{seed}.ckpt`` name comes last, and only with
    ``allow_legacy``."""
    hub = HUB_CHECKPOINTS[family].format(seed=seed)
    candidates = [checkpoints_dir / hub, checkpoints_dir / "checkpoints" / hub]
    if allow_legacy:
        candidates.append(legacy_checkpoint_path(checkpoints_dir, family, seed))
    return candidates


def resolve_checkpoint(checkpoints_dir: Path, family: str, seed: int,
                       allow_legacy: bool = False) -> Path:
    """The first existing candidate; exits listing every name tried otherwise.

    A checkpoint present only under the legacy (paper-submission-release) name is refused unless
    ``allow_legacy``; with it, it is used with a warning."""
    legacy = legacy_checkpoint_path(checkpoints_dir, family, seed)
    candidates = checkpoint_candidates(checkpoints_dir, family, seed, allow_legacy)
    for c in candidates:
        if c.exists():
            if c == legacy:
                print(f"WARNING: using {c}, found only under the legacy "
                      f"{{family}}_seed{{seed}}.ckpt name (--allow-legacy-checkpoint-names). "
                      f"That is how the paper-submission-release checkpoints were named; "
                      f"if this file holds paper-submission weights, every forecast it produces "
                      f"is wrong for the camera-ready configs and statistics.",
                      file=sys.stderr, flush=True)
            return c
    hub = HUB_CHECKPOINTS[family].format(seed=seed)
    fetch = (f"Fetch the camera-ready weights, published as {hub}, with\n"
             f"  hf download forma-lab-mccombs/forma --include \"checkpoints/*\" --local-dir .\n")
    if legacy.exists():
        sys.exit(
            f"ERROR: no checkpoint for {family} seed {seed} under its Hub name; found only "
            f"{legacy}.\n"
            f"{{family}}_seed{{seed}}.ckpt is how the paper-submission release named "
            f"its checkpoints, so this may be a paper-submission checkpoint, which is not valid "
            f"against the camera-ready configs and statistics.\n"
            f"{fetch}"
            f"or, if this file is known to hold the camera-ready weights, pass "
            f"--allow-legacy-checkpoint-names."
        )
    tried = "\n".join(f"  {c}" for c in candidates)
    sys.exit(
        f"ERROR: no checkpoint for {family} seed {seed}. Looked for:\n{tried}\n"
        f"{fetch}"
        f"or point --checkpoints-dir at the directory that holds them."
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, help="Forma seed config yaml (single-seed mode).")
    ap.add_argument("--checkpoint", type=Path, help="Checkpoint .ckpt (single-seed mode).")
    ap.add_argument("--family", choices=sorted(FAMILIES), help="Run all 5 seeds of a family.")
    ap.add_argument("--data-dir", type=Path, required=True,
                    help="ProForma-20Q build directory (canonical): tuple_test + reg-stats + firm map.")
    ap.add_argument("--out", type=Path, default=Path("results/forecasts"),
                    help="Output directory for per-seed forecast parquets.")
    ap.add_argument("--configs-dir", type=Path, default=REPO_ROOT / "configs")
    ap.add_argument("--checkpoints-dir", type=Path, default=REPO_ROOT / "checkpoints")
    ap.add_argument("--allow-legacy-checkpoint-names", action="store_true",
                    help="--family: also accept {family}_seed{seed}.ckpt, the name the "
                         "paper-submission-release checkpoints used. Off by default so submission "
                         "weights are never run silently with camera-ready configs.")
    ap.add_argument("--allow-r13-checkpoints", action="store_true",
                    help="--family: run a checkpoint whose sha256 is a published submission "
                         "checkpoint's, with a warning. Off by default: paper-submission weights "
                         "sit under the same Hub names as the camera-ready ones and are not "
                         "valid against the camera-ready build.")
    ap.add_argument("--validate", action="store_true",
                    help="Run `proforma20q validate` on each produced forecast.")
    ap.add_argument("--firm-map", type=Path, default=None,
                    help="Explicit int->gvkey firm id map. Default: the build's "
                         "firm_id_map__<suffix>.csv (else firm_id_map.csv) in --data-dir.")
    ap.add_argument("--derive-firm-map-from-raw", type=Path, default=None,
                    metavar="RAW.PARQUET",
                    help="If the build has no firm id map (builds before upstream "
                         "proforma-20q 8ab889c, issue #13), "
                         "rebuild it from the raw Compustat panel using the build's "
                         "own rule. Verified against the tuple view before use.")
    args = ap.parse_args()

    # Inference itself does not import the benchmark package, but the forecasts
    # this produces are only useful once scored with it -- so say so up front
    # rather than letting the reviewer discover it after a long run.
    from forma._deps import require_proforma20q, warn_if_missing
    if args.validate:
        require_proforma20q("--validate")
    else:
        warn_if_missing("scoring the forecasts this produces "
                        "(`proforma20q evaluate`)")

    if args.family:
        produced = []
        for seed in SEEDS:
            cfg = args.configs_dir / FAMILIES[args.family].format(seed=seed)
            ckpt = resolve_checkpoint(args.checkpoints_dir, args.family, seed,
                                      allow_legacy=args.allow_legacy_checkpoint_names)
            check_checkpoint_content(ckpt, args.family, seed,
                                     allow_r13=args.allow_r13_checkpoints)
            print(f"[{args.family} seed {seed}]")
            produced.append(predict_one(cfg, ckpt, args.data_dir, args.out, args.validate,
                                        firm_map=args.firm_map,
                                        derive_firm_map_from_raw=args.derive_firm_map_from_raw))
        print(f"\nProduced {len(produced)} per-seed forecasts for {args.family}.")
        print("Combine into the 5-seed mixture with:")
        print(f"  python scripts/materialize_seed_mixture.py --src {args.out} "
              f"--dest <mixture dir> "
              f"--arm '{args.family}__pf_full__*__test__predictions.parquet' "
              f"--expect-seeds 5 --expect-family {FAMILY_DENSITY[args.family]}")
        return 0

    if not args.config or not args.checkpoint:
        ap.error("provide --family, or both --config and --checkpoint")
    predict_one(args.config, args.checkpoint, args.data_dir, args.out, args.validate,
                firm_map=args.firm_map,
                derive_firm_map_from_raw=args.derive_firm_map_from_raw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
