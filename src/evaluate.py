"""Regression evaluation, ablation reporting, and diagnostic plotting helpers for CEP 1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    representation: str,
    n_features: int,
    fold_rmse: list[float] | None = None,
    fold_mae: list[float] | None = None,
) -> dict[str, Any]:
    """Compute out-of-fold RMSE, MAE, R2, and optional fold-level summary stats."""
    y_true_arr = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=np.float64).ravel()

    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    r2 = float(r2_score(y_true_arr, y_pred_arr))

    row: dict[str, Any] = {
        "representation": representation,
        "n_features": int(n_features),
        "oof_rmse": round(rmse, 6),
        "oof_mae": round(mae, 6),
        "oof_r2": round(r2, 6),
    }
    if fold_rmse:
        row["fold_rmse_mean"] = round(float(np.mean(fold_rmse)), 6)
        row["fold_rmse_std"] = round(float(np.std(fold_rmse)), 6)
    if fold_mae:
        row["fold_mae_mean"] = round(float(np.mean(fold_mae)), 6)
    return row


def build_ablation_table(
    rows: list[dict[str, Any]],
    sort_by: str = "oof_rmse",
    save_path: str | Path | None = None,
) -> pd.DataFrame:
    """Assemble, rank, and optionally persist the CV representation ablation table."""
    df = pd.DataFrame(rows)
    if not df.empty and sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=True).reset_index(drop=True)

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
    return df


def summarize_predictions(values: np.ndarray) -> dict[str, float | int]:
    """Compute summary statistics for test_df dwell-time predictions."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "p75": float(np.percentile(arr, 75)),
        "max": float(np.max(arr)),
    }


def save_residuals_and_predictions_plot(
    y_true: np.ndarray,
    oof_pred: np.ndarray,
    test_pred: np.ndarray,
    representation_label: str,
    save_path: str | Path,
) -> Path:
    """Save side-by-side OOF residual and test_df prediction histograms."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    residuals = np.asarray(y_true, dtype=np.float64).ravel() - np.asarray(oof_pred, dtype=np.float64).ravel()
    test_arr = np.asarray(test_pred, dtype=np.float64).ravel()

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].hist(residuals, bins=45, color="#1f4e78", alpha=0.85)
    axes[0].axvline(0.0, color="#c53030", linestyle="--", linewidth=1.2)
    axes[0].set_title(f"OOF Residuals ({representation_label})")
    axes[0].set_xlabel("y_train - y_oof")
    axes[0].set_ylabel("Count")

    axes[1].hist(test_arr, bins=45, color="#2f855a", alpha=0.85)
    axes[1].set_title("test_df Predicted Test-Bench Time (y_pred)")
    axes[1].set_xlabel("Predicted y")
    axes[1].set_ylabel("Count")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_modeling_anchor(
    payload: dict[str, Any],
    anchor_path: str | Path,
) -> Path:
    """Persist Notebook 3 modeling metadata and metrics as JSON."""
    out_path = Path(anchor_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return out_path