"""Feature pruning, alignment, label encoding, and dimensionality reduction helpers for CEP 1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .data_audit import is_categorical_series


def load_eda_anchor(anchor_path: str | Path) -> dict[str, Any]:
    """Load the Notebook 1 EDA anchor JSON."""
    with open(Path(anchor_path), "r", encoding="utf-8") as fh:
        return json.load(fh)


def prune_and_align_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    eda_anchor: dict[str, Any],
    target_col: str = "y",
    id_col: str = "ID",
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, list[str], list[str]]:
    """Drop zero_var_train (plus ID/target) and align X_test to X_train without test leakage."""
    resolved_target = eda_anchor.get("target_col") or target_col
    id_cols = eda_anchor.get("id_cols") or ([id_col] if id_col in test_df.columns else [])
    zero_var_train = list(eda_anchor.get("zero_var_train", []))

    test_ids = (
        test_df[id_col].to_numpy()
        if id_col in test_df.columns
        else np.arange(len(test_df))
    )
    y_train = train_df[resolved_target].to_numpy(dtype=np.float64)

    drop_from_x = set(zero_var_train) | set(id_cols) | {resolved_target}
    feature_cols = [c for c in train_df.columns if c not in drop_from_x]

    X_train = train_df[feature_cols].copy()
    X_test = test_df.reindex(columns=feature_cols).copy()

    test_constant_in_kept = [c for c in feature_cols if X_test[c].nunique(dropna=False) <= 1]
    return X_train, X_test, y_train, test_ids, feature_cols, test_constant_in_kept


def fit_transform_label_encoders(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    unseen_sentinel: int = -1,
) -> tuple[np.ndarray, np.ndarray, dict[str, LabelEncoder], list[str], dict[str, int]]:
    """Fit LabelEncoder per categorical column on X_train only; guard unseen X_test labels."""
    categorical_cols = [c for c in X_train.columns if is_categorical_series(X_train[c])]

    encoders: dict[str, LabelEncoder] = {}
    unseen_counts: dict[str, int] = {}

    X_train_enc = X_train.copy()
    X_test_enc = X_test.copy()

    for col in categorical_cols:
        train_vals = X_train[col].astype(str).fillna("__MISSING__")
        test_vals = X_test[col].astype(str).fillna("__MISSING__")

        encoder = LabelEncoder()
        X_train_enc[col] = encoder.fit_transform(train_vals)

        known_classes = set(encoder.classes_)
        unseen_mask = ~test_vals.isin(known_classes)
        unseen_counts[col] = int(unseen_mask.sum())

        if unseen_mask.any():
            mapped = np.empty(len(test_vals), dtype=np.int64)
            mapped[unseen_mask.to_numpy()] = unseen_sentinel
            seen_mask = ~unseen_mask
            mapped[seen_mask.to_numpy()] = encoder.transform(test_vals[seen_mask])
            X_test_enc[col] = mapped
        else:
            X_test_enc[col] = encoder.transform(test_vals)

        encoders[col] = encoder

    train_arr = X_train_enc.apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    test_arr = X_test_enc.apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    return train_arr, test_arr, encoders, categorical_cols, unseen_counts


def fit_transform_pca(
    X_train_enc: np.ndarray,
    X_test_enc: np.ndarray,
    variance_threshold: float = 0.95,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, StandardScaler, PCA, np.ndarray, int]:
    """Fit StandardScaler and PCA strictly on training features to reach variance_threshold."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_enc)
    X_test_scaled = scaler.transform(X_test_enc)

    pca_full = PCA(random_state=random_state).fit(X_train_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp = int(np.searchsorted(cum_var, variance_threshold) + 1)
    n_components = min(n_comp, X_train_scaled.shape[1])

    pca = PCA(n_components=n_components, random_state=random_state)
    X_train_pca = pca.fit_transform(X_train_scaled).astype(np.float32)
    X_test_pca = pca.transform(X_test_scaled).astype(np.float32)

    return X_train_pca, X_test_pca, scaler, pca, cum_var, n_components


def save_feature_artifacts(
    processed_dir: str | Path,
    models_dir: str | Path,
    interim_dir: str | Path,
    X_train_enc: np.ndarray,
    X_test_enc: np.ndarray,
    X_train_pca: np.ndarray,
    X_test_pca: np.ndarray,
    y_train: np.ndarray,
    test_ids: np.ndarray,
    encoders: dict[str, LabelEncoder],
    scaler: