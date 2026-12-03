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

"""
Configuration utilities for data processing.

This module contains functions for loading and parsing configuration files,
and extracting feature/metadata column definitions.
"""

import yaml
import pandas as pd
from pathlib import Path
from typing import Dict, List, Set, Optional


def load_raw_data(data_path: str) -> pd.DataFrame:
    """
    Load raw Compustat data.

    Args:
        data_path: Path to raw data file

    Returns:
        DataFrame with raw financial data
    """
    if data_path.endswith('.parquet'):
        df = pd.read_parquet(data_path, engine='fastparquet')
    elif data_path.endswith('.csv'):
        df = pd.read_csv(data_path)
    else:
        raise ValueError(f"Unsupported file format: {data_path}")

    return df


def load_ytd_features_config(config_path: str) -> List[str]:
    """
    Load YTD features configuration from YAML file.

    Args:
        config_path: Path to YTD features YAML file

    Returns:
        List of YTD feature names (without 'y' suffix)
    """
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        # Remove 'y' suffix from each feature to get base names
        ytd_features = config.get('ytd_features', [])
        base_features = [feat[:-1] if feat.endswith('y') else feat for feat in ytd_features]
        return base_features
    except FileNotFoundError:
        print(f"Warning: YTD features config not found at {config_path}, using empty list")
        return []


def load_feature_sets_config(config_path: str) -> Dict:
    """
    Load feature sets configuration from YAML file.

    Args:
        config_path: Path to feature sets YAML file

    Returns:
        Dictionary containing feature set definitions
    """
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def collect_section_columns(feature_sets_config: Dict, feature_set_name: str, section: str) -> Set[str]:
    """
    Recursively collect columns under a specific section (e.g., cash_flow) for a feature set.
    """
    cols = set()
    fs = feature_sets_config['feature_sets'].get(feature_set_name, {})
    # Add current section
    if section in fs and isinstance(fs[section], list):
        cols.update(fs[section])
    # Include from included sets
    if 'include_sets' in fs:
        for inc in fs['include_sets']:
            cols.update(collect_section_columns(feature_sets_config, inc, section))
    return cols


def get_metadata_cols(feature_sets_config: Dict) -> Set[str]:
    """
    Get metadata columns from feature sets configuration.

    Args:
        feature_sets_config: Feature sets configuration dictionary

    Returns:
        Set of metadata column names, with firm_id and quarter ensured
    """
    metadata_cols = set(feature_sets_config.get('metadata_columns', []))

    # add the renames firm_id and quarter if not already present
    metadata_cols.update(['firm_id', 'quarter'])  # These are created during processing
    return metadata_cols


def get_feature_columns(feature_sets_config: Dict, feature_set_name: str) -> Set[str]:
    """
    Get the set of columns for a specific feature set.

    Args:
        feature_sets_config: Feature sets configuration dictionary
        feature_set_name: Name of the feature set (e.g., 'core', 'proforma')

    Returns:
        Set of column names to include
    """
    if feature_set_name not in feature_sets_config['feature_sets']:
        raise ValueError(f"Feature set '{feature_set_name}' not found in configuration")

    feature_set = feature_sets_config['feature_sets'][feature_set_name]
    columns = set()

    # Add metadata columns (always included)
    columns.update(get_metadata_cols(feature_sets_config))

    # Handle include_sets (e.g., pro_forma includes core)
    if 'include_sets' in feature_set:
        for included_set in feature_set['include_sets']:
            included_columns = get_feature_columns(feature_sets_config, included_set)
            columns.update(included_columns)

    # Add columns from each category
    for key, values in feature_set.items():
        if key in ['description', 'include_sets']:
            continue
        if isinstance(values, list):
            columns.update(values)

    return columns


def get_account_names_for_feature_set(
    feature_sets_config: Dict,
    feature_set_name: str,
    target_variables: List[str],
) -> List[str]:
    """Collect account names to use in tuple dataset for a given feature set.

    Includes:
      * All non-metadata feature names defined in the feature set (including inherited sets).
      * All target variable names from the main config.
      * All computed feature names listed under "computed" for the set and any included sets.

    Returns a sorted list of unique column names.
    """
    fs_all = feature_sets_config["feature_sets"]

    def collect_all_features(name: str, seen: Optional[Set[str]] = None) -> Set[str]:
        if seen is None:
            seen = set()
        if name in seen:
            return set()
        seen.add(name)
        fs = fs_all.get(name, {})
        cols: Set[str] = set()
        for key, vals in fs.items():
            if key in {"description", "include_sets"}:
                continue
            if isinstance(vals, list):
                cols.update(vals)
        # Recurse into included sets
        if "include_sets" in fs:
            for inc in fs["include_sets"]:
                cols.update(collect_all_features(inc, seen))

        # Add 'scale'
        cols.add("scale")
        return cols

    feature_cols = collect_all_features(feature_set_name)

    # Remove metadata columns from account names
    metadata_cols = set(feature_sets_config.get("metadata_columns", []))
    account_names = (feature_cols - metadata_cols).union(set(target_variables))
    return sorted(account_names)


def get_all_feature_names(feature_sets_config: Dict, feature_set_name: str) -> List[str]:
    """
    Get all non-metadata feature names for a feature set (for targets.all mode).

    Args:
        feature_sets_config: Feature sets configuration dictionary
        feature_set_name: Name of the feature set

    Returns:
        List of all feature names (excluding metadata)
    """
    feature_columns = get_feature_columns(feature_sets_config, feature_set_name)
    metadata_cols = get_metadata_cols(feature_sets_config)

    # Remove metadata columns and return sorted list
    feature_names = sorted(feature_columns - metadata_cols)
    return feature_names


def get_target_variables(data_config: Dict, feature_sets_config: Dict, feature_set_name: str) -> List[str]:
    """
    Get target variables from config, handling both old and new formats.

    Args:
        data_config: Data configuration dictionary
        feature_sets_config: Feature sets configuration dictionary
        feature_set_name: Name of the feature set being used

    Returns:
        List of target variable names
    """
    # Check for new format first
    targets_config = data_config.get('targets', {})

    if targets_config:
        # New format: targets.all and targets.variables
        use_all = targets_config.get('all', False)

        if use_all:
            # Use all features as targets
            target_variables = get_all_feature_names(feature_sets_config, feature_set_name)
            print(f"Using all {len(target_variables)} features as targets (targets.all=true)")
        else:
            # Use specified variables
            target_variables = targets_config.get('variables', [])
            if not target_variables:
                raise ValueError("targets.all is false but no targets.variables specified")
            print(f"Using {len(target_variables)} specified target variables")
    else:
        # Fall back to old format for backwards compatibility
        target_variables = data_config.get('target_variables', ['niq', 'fcfq'])
        print(f"Using legacy target_variables format: {target_variables}")

    return target_variables


def validate_targets_in_features(target_variables: List[str], feature_sets_config: Dict, feature_set_name: str) -> List[str]:
    """
    Validate that all target variables are included in the feature set and return valid ones.

    Args:
        target_variables: List of target variable names from main config
        feature_sets_config: Feature sets configuration dictionary
        feature_set_name: Name of the feature set being used

    Returns:
        List of validated target variables that exist in the feature set
    """
    feature_columns = get_feature_columns(feature_sets_config, feature_set_name)

    valid_targets = []
    invalid_targets = []

    for target in target_variables:
        if target in feature_columns:
            valid_targets.append(target)
        else:
            invalid_targets.append(target)

    if invalid_targets:
        print(f"Warning: Target variables not found in feature set '{feature_set_name}': {invalid_targets}")
        print(f"These targets will be ignored. Valid targets: {valid_targets}")

    if not valid_targets:
        raise ValueError(f"No valid target variables found in feature set '{feature_set_name}'. Available features: {sorted(feature_columns)}")

    return valid_targets


def dataset_suffix(feature_set: str, dataset_tag: Optional[str] = None) -> str:
    """Build the processed-file suffix for a (feature_set, dataset_tag) pair.

    When dataset_tag is set, files are named "{kind}__{feature_set}__{tag}.parquet".
    When it is missing, the legacy "{kind}__{feature_set}.parquet" naming is used.
    """
    if dataset_tag:
        return f"{feature_set}__{dataset_tag}"
    return feature_set


DEFAULT_PROCESSED_DIR = "data/processed"

ID_MAP_FILENAMES = {
    "firm": "firm_id_map.csv",
    "account": "account_id_map.csv",
    "industry": "industry_id_map.csv",
}


def resolve_id_map_path(
    data_config: Optional[Dict], which: str, processed_dir: Optional[Path] = None
) -> Path:
    """Single source of truth for the firm/account/industry id-map paths.

    ``data.{which}_id_map_path`` if set, else the build's own map in
    ``processed_dir`` (which defaults to ``data.processed_dir``, then
    ``data/processed``). proforma-20q's build writes
    ``{which}_id_map__<suffix>.csv`` (``<suffix>`` = :func:`dataset_suffix` of
    ``data.feature_set`` / ``data.dataset_tag``; upstream gh#13), so that name
    is preferred and the unsuffixed ``{which}_id_map.csv`` of older layouts is
    the fallback, as in scripts/llm/llm_tuple_source.build_id_map_path. When
    neither exists the suffixed path is returned, so a missing-file error names
    the file the build writes. Without ``data.feature_set`` there is no suffix
    and the unsuffixed name is used. The id maps are append-only registries that
    make_dataset extends and the tuples' integer ids index into, so they
    belong to the build in ``processed_dir``. An explicit path whose parent
    directory is not ``processed_dir`` itself raises -- including a file in a
    *subdirectory* of ``processed_dir``: a build in e.g. ``data/processed_r14/``
    must never read or write ``data/processed/``'s maps because a config
    copied from an older round still names them. The directories are compared
    after resolving, but the map file itself is not resolved, so a map inside
    ``processed_dir`` that is a symlink into another store is accepted.
    """
    if which not in ID_MAP_FILENAMES:
        raise ValueError(f"unknown id map {which!r}; expected one of {sorted(ID_MAP_FILENAMES)}")
    data_config = data_config or {}
    if processed_dir is None:
        processed_dir = data_config.get("processed_dir", DEFAULT_PROCESSED_DIR)
    processed_dir = Path(processed_dir)
    key = f"{which}_id_map_path"
    explicit = data_config.get(key)
    if not explicit:
        plain = processed_dir / ID_MAP_FILENAMES[which]
        feature_set = data_config.get("feature_set")
        if not feature_set:
            return plain
        suffix = dataset_suffix(feature_set, data_config.get("dataset_tag"))
        suffixed = processed_dir / f"{Path(ID_MAP_FILENAMES[which]).stem}__{suffix}.csv"
        return plain if not suffixed.exists() and plain.exists() else suffixed
    path = Path(explicit)
    if path.parent.resolve() != processed_dir.resolve():
        raise ValueError(
            f"data.{key}={str(explicit)!r} is not inside data.processed_dir="
            f"{str(processed_dir)!r}. The id maps belong to the build in processed_dir; "
            f"reading/writing another directory's maps mixes builds. Point {key} into "
            f"processed_dir or drop it (it defaults to the build's "
            f"<processed_dir>/{Path(ID_MAP_FILENAMES[which]).stem}__<suffix>.csv, "
            f"else <processed_dir>/{ID_MAP_FILENAMES[which]})."
        )
    return path


class UntaggedDatasetFallbackError(FileNotFoundError):
    """A tagged processed file is missing but a different build is on disk.

    Raised when ``dataset_tag`` is configured, the tagged file does not exist,
    and an untagged (legacy-named) file for the same kind/feature_set does.
    The untagged file is a *different build* -- different split years,
    regularization chains or kurtosis target -- so silently substituting it
    trains/scores on the wrong data (issue #236). Subclasses
    FileNotFoundError because the file the config asked for is missing.
    """


class UnspecifiedDatasetTagError(UntaggedDatasetFallbackError):
    """No dataset_tag was given, but tagged builds of the file exist.

    Eval-side guard: an eval pool assembled without a ``config.yaml`` (or
    whose config lacks ``data.dataset_tag``) would otherwise score against
    the untagged truth by default while the intended tagged truth sits next
    to it. Pass the tag explicitly, or ``--dataset_tag=`` (equals sign, empty
    value) to choose the untagged build on purpose.
    """


def tagged_siblings(
    data_dir: Path, kind: str, feature_set: str, ext: str = "parquet"
) -> List[Path]:
    """Tagged builds ``{kind}__{feature_set}__*.{ext}`` present in ``data_dir``."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        return []
    return sorted(data_dir.glob(f"{kind}__{feature_set}__*.{ext}"))


def resolve_dataset_path(
    data_dir: Path,
    kind: str,
    feature_set: str,
    dataset_tag: Optional[str] = None,
    ext: str = "parquet",
) -> Path:
    """Find a processed-data file for (kind, feature_set, dataset_tag).

    - No ``dataset_tag``: the legacy untagged path
      ``{kind}__{feature_set}.{ext}`` (existence is the caller's check).
    - ``dataset_tag`` set and the tagged file exists: the tagged path.
    - ``dataset_tag`` set, tagged file missing, untagged file present:
      raises :class:`UntaggedDatasetFallbackError`. There is deliberately NO
      silent fallback -- the untagged file is another build, and quietly
      using it is how a replica scored against the wrong truth in #236.
    - ``dataset_tag`` set and neither exists: the (missing) tagged path, so
      the caller's own missing-file handling reports the name it expected.

    To use an untagged build on purpose, leave ``dataset_tag`` unset.
    """
    data_dir = Path(data_dir)
    untagged = data_dir / f"{kind}__{feature_set}.{ext}"
    if not dataset_tag:
        return untagged
    tagged = data_dir / f"{kind}__{feature_set}__{dataset_tag}.{ext}"
    if tagged.exists():
        return tagged
    if untagged.exists():
        raise UntaggedDatasetFallbackError(
            f"dataset_tag={dataset_tag!r} is set but the tagged file is missing:\n"
            f"  expected: {tagged}\n"
            f"An untagged file exists at {untagged}, but it is a DIFFERENT build "
            f"and will not be used as a substitute (no silent tagged->untagged "
            f"fallback; see issue #236). Ship/copy the tagged file into "
            f"{data_dir}, or -- only if you really mean the untagged legacy build "
            f"-- unset data.dataset_tag."
        )
    return tagged


def parse_cfg_list(lst) -> List[str]:
    """
    Robustly convert YAML-loaded value (which may be list, string, None) into list of feature names.

    Args:
        lst: YAML-loaded value (list, string, or None)

    Returns:
        List of cleaned feature names
    """
    if lst is None:
        return []
    if isinstance(lst, list):
        raw_items = lst
    elif isinstance(lst, str):
        # Split on newlines in case of malformed YAML like "-ltq" lines without spaces
        raw_items = [line.strip() for line in lst.splitlines() if line.strip()]
    else:
        raw_items = [str(lst)]
    clean = []
    for item in raw_items:
        if item.startswith('-') and len(item) > 1:
            clean.append(item[1:].strip())
        else:
            clean.append(item.strip())
    return [c for c in clean if c]

