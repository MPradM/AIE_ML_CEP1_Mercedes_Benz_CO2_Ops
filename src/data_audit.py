"""Data quality, cardinality, and zero-variance audit helpers for CEP 1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def is_categorical_series(series: pd.Series) -> bool:
    """Detect object, string/StringDtype (Pandas 3.x safe), or categorical columns."""
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def audit_train_test_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str = "y",
    id_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit nulls, unique cardinality, dtypes, and zero-variance columns across splits."""
    resolved_id_cols = [
        c for c in (id_cols or ["ID"]) if c in train_df.columns and c in test_df.columns
    ]
    exclude_cols = set(resolved_id_cols) | ({target_col} if target_col in train_df.columns else set())
    common_features = [c for c in train_df.columns if c in test_df.columns and c not in exclude_cols]

    audit_df = pd.DataFrame(
        {
            "feature": common_features,
            "dtype_train": [str(train_df[c].dtype) for c in common_features],
            "dtype_test": [str(test_df[c].dtype) for c in common_features],
            "nulls_train": [int(train_df[c].isna().sum()) for c in common_features],
            "nulls_test": [int(test_df[c].isna().sum()) for c in common_features],
            "nunique_train": [int(train_df[c].nunique(dropna=True)) for c in common_features],
            "nunique_test": [int(test_df[c].nunique(dropna=True)) for c in common_features],
        }
    )

    audit_df["zero_var_train"] = audit_df["nunique_train"] <= 1
    audit_df["zero_var_test"] = audit_df["nunique_test"] <= 1
    audit_df["zero_var_union"] = audit_df["zero_var_train"] | audit_df["zero_var_test"]

    zero_var_train = audit_df.loc[audit_df["zero_var_train"], "feature"].tolist()
    zero_var_test = audit_df.loc[audit_df["zero_var_test"], "feature"].tolist()
    zero_var_union = audit_df.loc[audit_df["zero_var_union"], "feature"].tolist()
    categorical_cols = [c for c in common_features if is_categorical_series(train_df[c])]

    target_summary: dict[str, float] | None = None
    if target_col in train_df.columns:
        desc = train_df[target_col].describe()
        target_summary = {k: float(v) for k, v in desc.to_dict().items()}

    summary: dict[str, Any] = {
        "target_col": target_col if target_col in train_df.columns else None,
        "id_cols": resolved_id_cols,
        "train_shape": list(train_df.shape),
        "test_shape": list(test_df.shape),
        "total_nulls_train": int(audit_df["nulls_train"].sum()),
        "total_nulls_test": int(audit_df["nulls_test"].sum()),
        "categorical_cols": categorical_cols,
        "zero_var_train": zero_var_train,
        "zero_var_test": zero_var_test,
        "zero_var_union": zero_var_union,
        "pruning_policy": "zero_var_train",
        "columns_to_drop_modeling": sorted(set(zero_var_train) | set(resolved_id_cols)),
        "target_summary": target_summary,
    }
    return audit_df, summary


def save_audit_artifacts(
    audit_df: pd.DataFrame,
    summary: dict[str, Any],
    audit_csv_path: str | Path,
    anchor_json_path: str | Path,
    project_root: str | Path | None = None,
) -> None:
    """Persist the feature audit CSV and JSON anchor for downstream notebooks."""
    csv_path = Path(audit_csv_path)
    json_path = Path(anchor_json_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    audit_df.to_csv(csv_path, index=False)

    payload = dict(summary)
    if project_root is not None:
        root = Path(project_root).resolve()
        try:
            payload["audit_table_path"] = str(csv_path.resolve().relative_to(root))
        except ValueError:
            payload["audit_table_path"] = str(csv_path.resolve())
    else:
        payload["audit_table_path"] = str(csv_path)

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)