"""XGBoost 5-fold CV ablation, refit, and test_df inference helpers for CEP 1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

DEFAULT_XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 400,
    "learning_rate": 0.03,
    "max_depth": 4,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "n_jobs": -1,
    "tree_method": "hist",
}


def run_cv_ablation(
    X: np.ndarray,
    y: np.ndarray,
    representation: str,
    xgb_params: dict[str, Any] | None = None,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run leakage-free K-fold CV for XGBRegressor and return summary metrics + OOF preds."""
    params = dict(DEFAULT_XGB_PARAMS)
    if xgb_params:
        params.update(xgb_params)
    params["random_state"] = random_state

    y_arr = np.asarray(y, dtype=np.float64).ravel()
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    oof_pred = np.zeros_like(y_arr, dtype=np.float64)
    fold_rmse: list[float] = []
    fold_mae: list[float] = []

    for tr_idx, va_idx in kf.split(X):
        model = XGBRegressor(**params)
        model.fit(
            X[tr_idx],
            y_arr[tr_idx],
            eval_set=[(X[va_idx], y_arr[va_idx])],
            verbose=False,
        )
        preds = model.predict(X[va_idx])
        oof_pred[va_idx] = preds
        fold_rmse.append(float(np.sqrt(mean_squared_error(y_arr[va_idx], preds))))
        fold_mae.append(float(mean_absolute_error(y_arr[va_idx], preds)))

    metrics = {
        "representation": representation,
        "n_features": int(X.shape[1]),
        "oof_rmse": float(np.sqrt(mean_squared_error(y_arr, oof_pred))),
        "oof_mae": float(mean_absolute_error(y_arr, oof_pred)),
        "oof_r2": float(r2_score(y_arr, oof_pred)),
        "fold_rmse_mean": float(np.mean(fold_rmse)),
        "fold_rmse_std": float(np.std(fold_rmse)),
        "fold_mae_mean": float(np.mean(fold_mae)),
    }
    return metrics, oof_pred


def fit_and_predict_test(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    test_ids: np.ndarray,
    xgb_params: dict[str, Any] | None = None,
    random_state: int = 42,
    min_dwell_time: float = 0.0,
) -> tuple[XGBRegressor, pd.DataFrame]:
    """Fit XGBRegressor on full training matrix and return aligned test_df predictions."""
    params = dict(DEFAULT_XGB_PARAMS)
    if xgb_params:
        params.update(xgb_params)
    params["random_state"] = random_state

    model = XGBRegressor(**params)
    model.fit(X_train, np.asarray(y_train, dtype=np.float64).ravel(), verbose=False)

    raw_preds = model.predict(X_test)
    clipped_preds = np.clip(raw_preds, a_min=min_dwell_time, a_max=None).astype(np.float64)

    pred_df = pd.DataFrame(
        {
            "ID": np.asarray(test_ids).ravel(),
            "y_pred": clipped_preds,
        }
    )
    return model, pred_df


def save_model_and_predictions(
    model: XGBRegressor,
    pred_df: pd.DataFrame,
    model_path: str | Path,
    predictions_path: str | Path,
) -> None:
    """Persist fitted XGBRegressor binary and ID-aligned test_df predictions CSV."""
    mod_file = Path(model_path)
    pred_file = Path(predictions_path)
    mod_file.parent.mkdir(parents=True, exist_ok=True)
    pred_file.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, mod_file)
    pred_df.to_csv(pred_file, index=False)