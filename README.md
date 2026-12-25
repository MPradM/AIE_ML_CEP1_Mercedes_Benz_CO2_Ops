# AIE ML (CEP 1) — Mercedes-Benz CO2 Ops

Optimize Mercedes-Benz test-bench dwell time to lower $\text{CO}_2$ emissions without compromising safety standards using a leakage-free tabular ML pipeline built under **CRISP-DM** and **Microsoft TDSP**.

- **Repository:** `AIE_ML_CEP1_Mercedes_Benz_CO2_Ops`
- **Remote URL:** `https://github.com/MPradM/AIE_ML_CEP1_Mercedes_Benz_CO2_Ops.git`
- **Author:** Pradipta M. (`MPradM`)
- **Primary Model:** `XGBRegressor` on pruned, label-encoded features (`364` columns)

---

## Executive Summary & Key Results

The dataset (`train.csv`: `4,209 × 378`, `test.csv`: `4,209 × 377`, target `y` mean `100.67`, std `12.68`, range `72.11–265.32`) contains **0 missing values** and **8 categorical configuration columns** (`X0`–`X6`, `X8`). Following a strict train-only zero-variance pruning policy (`zero_var_train`, 12 columns removed; 5 test-only constant columns logged as diagnostics without leakage), 5-fold cross-validation compared the pruned label-encoded matrix against a train-fitted 95% PCA projection (`148` components):

| Representation | Features | OOF RMSE | OOF MAE | OOF $R^2$ | Fold RMSE (Mean ± Std) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `pruned_label_encoded_364` | 364 | **8.4570** | **5.3876** | **0.5550** | 8.3990 ± 0.9877 | **Selected for final inference** |
| `pca_95pct_148` | 148 | 8.9689 | 5.8988 | 0.4995 | 8.9221 ± 0.9139 | Baseline ablation |

**Takeaway:** Linear PCA reduced dimensionality by ~59% but degraded OOF RMSE by `+0.5119` (`-0.0555` $R^2$), confirming that tree splits on pruned categorical/binary configuration features preserve sharper decision boundaries for XGBoost. Final `test_df` predictions (`4,209` rows) have mean `100.96`, std `9.60`, and range `76.03–130.81`.

---

## Approach & Methodology

- **CRISP-DM (Domain & Leakage Control):** Frames test-bench time reduction around operational throughput and emissions savings while keeping feature pruning (`zero_var_train`), encoding, and CV strictly leakage-free.
- **Microsoft TDSP (Modular Handoffs):** Separates exploration, feature engineering, modeling, and serialization across notebooks, `src/` modules, JSON anchors (`data/interim/`), and versioned outputs.

---

## Repository Architecture

```text
AIE_ML_CEP1_Mercedes_Benz_CO2_Ops/
├── data/
│   ├── raw/                  # train.csv, test.csv (gitignored)
│   ├── interim/              # 01_eda_anchor.json, 02_features_anchor.json, 03_modeling_anchor.json
│   └── processed/            # *.npy matrices and test_predictions_xgboost.csv
├── notebooks/
│   ├── 01_eda_variance_audit.ipynb
│   ├── 02_encoding_dim_reduction.ipynb
│   └── 03_xgboost_modeling_inference.ipynb
├── src/
│   ├── __init__.py
│   ├── data_audit.py
│   ├── features.py
│   ├── train_xgb.py
│   └── evaluate.py
├── models/
│   ├── .gitkeep
│   └── xgb_mercedes_co2_ops.joblib
├── outputs/
│   ├── figures/              # 02_pca_cumulative_variance.png, 03_xgb_residuals_and_test_preds.png
│   ├── reports/
│   └── tables/               # 01_train_test_audit.csv, 03_xgb_cv_ablation.csv
├── .gitignore
├── requirements.txt
└── README.md


Reproducibility & Execution Order

    git clone [https://github.com/MPradM/AIE_ML_CEP1_Mercedes_Benz_CO2_Ops.git](https://github.com/MPradM/AIE_ML_CEP1_Mercedes_Benz_CO2_Ops.git)
    cd AIE_ML_CEP1_Mercedes_Benz_CO2_Ops
    python -m venv .venv
    # Windows (PowerShell): .venv\Scripts\Activate.ps1
    # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt

1. Place train.csv and test.csv in data/raw/.

2. Run notebooks/01_eda_variance_audit.ipynb (null/cardinality audit, zero-variance identification, anchor export).

3. Run notebooks/02_encoding_dim_reduction.ipynb (zero_var_train pruning, X_test alignment, label encoding with unseen-category guard, train-fit PCA).

4. Run notebooks/03_xgboost_modeling_inference.ipynb (5-fold CV ablation, final XGBRegressor fit, test_predictions_xgboost.csv export).


Limitations & Next Iterations

- Extreme dwell-time tails: Residual diagnostics show positive skew on rare high-dwell configurations (y up to 265.32), motivating future log-target or quantile-loss experiments.

- Folder naming parity: Confirm your local workspace directory matches AIE_ML_CEP1_Mercedes_Benz_CO2_Ops and verify git remote -v before pushing.