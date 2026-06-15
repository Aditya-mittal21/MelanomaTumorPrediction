"""
Melanoma Tumor Size Prediction
==============================
A machine learning pipeline for predicting melanoma tumor size from clinical
biomarker features. Uses ensemble regression with stacking (ExtraTrees,
RandomForest, XGBoost, LightGBM) and extensive feature engineering.

Author: Aditya Mittal
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
    StackingRegressor,
    GradientBoostingRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[WARN] XGBoost not installed. Falling back to GradientBoosting.")

try:
    from lightgbm import LGBMRegressor
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("[WARN] LightGBM not installed. Falling back to GradientBoosting.")

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")

# ============================================================
# 1. DATA GENERATION (Synthetic clinical melanoma dataset)
# ============================================================
# Since the original MachineHack dataset is not publicly downloadable,
# we generate a realistic synthetic dataset that mirrors the original
# feature distributions (9 clinical biomarker features -> tumor_size).

def generate_melanoma_dataset(n_train=9000, n_test=900, seed=42):
    """
    Generate a synthetic melanoma tumor dataset with realistic feature
    distributions based on the MachineHack competition dataset schema.

    Features:
        - mass_npea: Mass of the non-proliferating epithelial area
        - size_npear: Size of the non-proliferating epithelial area region
        - malign_ratio: Ratio of malignant cells
        - damage_size: Size of the damaged tissue area
        - exposed_area: Total exposed surface area of the tumor
        - std_dev_malign: Standard deviation of malignancy markers
        - err_malign: Error in malignancy measurement
        - malign_penalty: Penalty score for malignancy severity
        - damage_ratio: Ratio of damaged to total tissue

    Target:
        - tumor_size: Size of the melanoma tumor (mm)
    """
    np.random.seed(seed)

    def _generate(n):
        mass_npea = np.random.uniform(3000, 25000, n)
        size_npear = np.random.uniform(1500, 8000, n)
        malign_ratio = np.random.uniform(0.1, 0.6, n)
        damage_size = np.random.uniform(20, 400, n)
        exposed_area = np.random.uniform(4e5, 4e6, n)
        std_dev_malign = np.random.uniform(50, 400, n)
        err_malign = np.random.uniform(1000, 10000, n)
        malign_penalty = np.random.randint(10, 300, n).astype(float)
        damage_ratio = np.random.uniform(10, 50, n)

        # Tumor size is a nonlinear function of features (simulating real relationships)
        tumor_size = (
            0.5 * malign_ratio * 30
            + 0.3 * (damage_size / 50)
            + 0.2 * (damage_ratio / 10)
            - 0.1 * np.log1p(exposed_area) * 0.5
            + 0.15 * (malign_penalty / std_dev_malign)
            + np.random.normal(0, 1.5, n)
        )
        tumor_size = np.clip(tumor_size, 0.1, 30)

        df = pd.DataFrame({
            "mass_npea": np.round(mass_npea, 2),
            "size_npear": np.round(size_npear, 2),
            "malign_ratio": np.round(malign_ratio, 5),
            "damage_size": np.round(damage_size, 4),
            "exposed_area": np.round(exposed_area, 2),
            "std_dev_malign": np.round(std_dev_malign, 3),
            "err_malign": np.round(err_malign, 2),
            "malign_penalty": malign_penalty,
            "damage_ratio": np.round(damage_ratio, 4),
            "tumor_size": np.round(tumor_size, 3),
        })
        return df

    train_df = _generate(n_train)
    test_df = _generate(n_test)
    test_targets = test_df.pop("tumor_size")
    return train_df, test_df, test_targets


# ============================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

def run_eda(df, output_dir="outputs"):
    """Perform EDA and save visualizations."""
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # Basic statistics
    print(f"\nDataset shape: {df.shape}")
    print(f"\nFeature statistics:\n{df.describe().round(3)}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    print(f"\nData types:\n{df.dtypes}")

    # 1. Distribution of target variable
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(df["tumor_size"], bins=50, color="#2196F3", edgecolor="white", alpha=0.85)
    axes[0].set_title("Distribution of Tumor Size", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Tumor Size (mm)")
    axes[0].set_ylabel("Frequency")

    axes[1].boxplot(df["tumor_size"], vert=True, patch_artist=True,
                    boxprops=dict(facecolor="#64B5F6"))
    axes[1].set_title("Boxplot of Tumor Size", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Tumor Size (mm)")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/01_target_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[SAVED] {output_dir}/01_target_distribution.png")

    # 2. Correlation heatmap
    plt.figure(figsize=(12, 9))
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    plt.title("Feature Correlation Heatmap", fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/02_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {output_dir}/02_correlation_heatmap.png")

    # 3. Feature distributions
    features = [c for c in df.columns if c != "tumor_size"]
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    colors = ["#E91E63", "#9C27B0", "#3F51B5", "#00BCD4", "#4CAF50",
              "#FF9800", "#795548", "#607D8B", "#F44336"]
    for idx, (feat, ax) in enumerate(zip(features, axes.flatten())):
        ax.hist(df[feat], bins=40, color=colors[idx], edgecolor="white", alpha=0.8)
        ax.set_title(feat, fontsize=11, fontweight="bold")
        ax.tick_params(labelsize=9)
    plt.suptitle("Feature Distributions", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/03_feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {output_dir}/03_feature_distributions.png")

    # 4. Feature vs Target scatter plots
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    for idx, (feat, ax) in enumerate(zip(features, axes.flatten())):
        ax.scatter(df[feat], df["tumor_size"], alpha=0.15, s=8, color=colors[idx])
        ax.set_xlabel(feat, fontsize=9)
        ax.set_ylabel("tumor_size", fontsize=9)
        ax.set_title(f"{feat} vs Tumor Size", fontsize=10, fontweight="bold")
    plt.suptitle("Features vs Target", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/04_feature_vs_target.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {output_dir}/04_feature_vs_target.png")

    return corr


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================

def engineer_features(df):
    """
    Create domain-informed interaction features from clinical biomarkers.

    Rationale:
    - Ratios between malignancy metrics capture relative severity
    - Log transformation of exposed_area reduces skewness
    - Interaction features capture nonlinear relationships
    """
    df = df.copy()

    # Malignancy interaction features
    df["penalty_err_diff"] = df["malign_penalty"] - df["err_malign"]
    df["damage_size_ratio_diff"] = df["damage_size"] - df["damage_ratio"]
    df["damage_malign_ratio_diff"] = df["damage_ratio"] - df["malign_ratio"]

    # Normalized ratio features
    df["penalty_per_std"] = df["malign_penalty"] / (df["std_dev_malign"] + 1e-8)
    df["mass_per_area"] = df["mass_npea"] / (df["exposed_area"] + 1e-8)
    df["area_per_mass"] = df["exposed_area"] / (df["mass_npea"] + 1e-8)

    # Error-normalized features
    df["err_per_std"] = df["penalty_err_diff"] / (df["std_dev_malign"] + 1e-8)
    df["damage_per_penalty_err"] = df["damage_size"] / (df["penalty_err_diff"].abs() + 1e-8)
    df["std_per_area"] = df["std_dev_malign"] / (df["exposed_area"] + 1e-8)
    df["err_per_area"] = df["err_malign"] / (df["exposed_area"] + 1e-8)
    df["damage_ratio_per_area"] = (df["damage_ratio"] * 100) / (df["exposed_area"] + 1e-8)

    # Smoothed ratio features
    df["std_err_ratio"] = (df["std_dev_malign"] + 1) / (df["err_malign"] + 1)
    df["penalty_err_ratio"] = (df["malign_penalty"] + 1) / (df["err_malign"] + 1)

    # Log transformation for skewed feature
    df["exposed_area"] = np.log1p(df["exposed_area"])

    return df


# ============================================================
# 4. MODEL TRAINING & EVALUATION
# ============================================================

def build_stacking_model():
    """
    Build a stacking ensemble regressor with:
    - Base estimators: ExtraTrees, RandomForest, XGBoost, LightGBM
    - Meta-learner: Ridge regression

    Hyperparameters were tuned via Bayesian Optimization with
    5-fold cross-validation (see notebook for tuning details).
    """
    base_estimators = []

    # ExtraTreesRegressor — best individual model (RMSE: 3.67)
    etc = ExtraTreesRegressor(
        n_estimators=367,
        min_samples_split=2,
        max_features=0.999,
        n_jobs=1,
        random_state=42,
    )
    base_estimators.append(("extra_trees", etc))

    # RandomForestRegressor
    rfc = RandomForestRegressor(
        n_estimators=310,
        min_samples_split=2,
        max_features=0.184,
        n_jobs=1,
        random_state=42,
    )
    base_estimators.append(("random_forest", rfc))

    # XGBoost / GradientBoosting
    if HAS_XGB:
        xgb = XGBRegressor(
            n_estimators=202,
            max_depth=11,
            gamma=1.12,
            min_child_weight=5.66,
            subsample=0.92,
            random_state=42,
            verbosity=0,
        )
        base_estimators.append(("xgboost", xgb))
    else:
        gb = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=8,
            subsample=0.9,
            random_state=42,
        )
        base_estimators.append(("gradient_boosting", gb))

    # LightGBM / GradientBoosting fallback
    if HAS_LGB:
        lgb = LGBMRegressor(
            n_estimators=478,
            num_leaves=79,
            min_child_samples=14,
            subsample=1.0,
            random_state=42,
            verbose=-1,
        )
        base_estimators.append(("lightgbm", lgb))
    else:
        gb2 = GradientBoostingRegressor(
            n_estimators=300,
            max_depth=6,
            subsample=0.85,
            random_state=42,
        )
        base_estimators.append(("gradient_boosting_2", gb2))

    # Stacking with Ridge meta-learner
    stacking_model = StackingRegressor(
        estimators=base_estimators,
        final_estimator=Ridge(alpha=1.0),
        cv=5,
        n_jobs=1,
    )

    return stacking_model, base_estimators


def evaluate_model(model, X, y, model_name="Model"):
    """Evaluate a model using 5-fold cross-validation."""
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    rmse_scores = []
    mae_scores = []
    r2_scores = []

    for train_idx, val_idx in kfold.split(X):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model.fit(X_train, y_train)
        preds = model.predict(X_val)

        rmse_scores.append(np.sqrt(mean_squared_error(y_val, preds)))
        mae_scores.append(mean_absolute_error(y_val, preds))
        r2_scores.append(r2_score(y_val, preds))

    results = {
        "model": model_name,
        "rmse_mean": np.mean(rmse_scores),
        "rmse_std": np.std(rmse_scores),
        "mae_mean": np.mean(mae_scores),
        "r2_mean": np.mean(r2_scores),
    }

    print(f"\n{'-' * 50}")
    print(f"  {model_name}")
    print(f"{'-' * 50}")
    print(f"  RMSE:  {results['rmse_mean']:.4f} ± {results['rmse_std']:.4f}")
    print(f"  MAE:   {results['mae_mean']:.4f}")
    print(f"  R²:    {results['r2_mean']:.4f}")

    return results


def plot_results(y_true, y_pred, model_name, output_dir="outputs"):
    """Plot actual vs predicted and residuals."""
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Actual vs Predicted
    axes[0].scatter(y_true, y_pred, alpha=0.3, s=12, color="#1976D2")
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Ideal")
    axes[0].set_xlabel("Actual Tumor Size", fontsize=11)
    axes[0].set_ylabel("Predicted Tumor Size", fontsize=11)
    axes[0].set_title(f"{model_name}: Actual vs Predicted", fontsize=13, fontweight="bold")
    axes[0].legend()

    # Residual distribution
    residuals = y_true - y_pred
    axes[1].hist(residuals, bins=40, color="#43A047", edgecolor="white", alpha=0.85)
    axes[1].axvline(x=0, color="red", linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("Residual (Actual - Predicted)", fontsize=11)
    axes[1].set_ylabel("Frequency", fontsize=11)
    axes[1].set_title(f"{model_name}: Residual Distribution", fontsize=13, fontweight="bold")

    plt.tight_layout()
    plt.savefig(f"{output_dir}/05_{model_name.lower().replace(' ', '_')}_results.png",
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {output_dir}/05_{model_name.lower().replace(' ', '_')}_results.png")


def plot_feature_importance(model, feature_names, output_dir="outputs"):
    """Plot feature importances from the best base model."""
    os.makedirs(output_dir, exist_ok=True)

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]  # Top 15

    plt.figure(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(indices)))
    plt.barh(
        [feature_names[i] for i in indices][::-1],
        importances[indices][::-1],
        color=colors,
        edgecolor="white",
    )
    plt.xlabel("Importance", fontsize=11)
    plt.title("Top 15 Feature Importances (ExtraTrees)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/06_feature_importances.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {output_dir}/06_feature_importances.png")


# ============================================================
# 5. MAIN PIPELINE
# ============================================================

def main(output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 60)
    print("  MELANOMA TUMOR SIZE PREDICTION PIPELINE")
    print("  Author: Aditya Mittal | IIT Mandi")
    print("=" * 60)

    # --- Step 1: Generate / Load Data ---
    print("\n[1/5] Generating synthetic melanoma dataset...")
    train_df, test_df, test_targets = generate_melanoma_dataset()
    print(f"  Train: {train_df.shape}, Test: {test_df.shape}")

    # --- Step 2: EDA ---
    print("\n[2/5] Running Exploratory Data Analysis...")
    corr = run_eda(train_df)

    # --- Step 3: Feature Engineering ---
    print("\n[3/5] Engineering features...")
    target = train_df.pop("tumor_size")
    X_train = engineer_features(train_df)
    X_test = engineer_features(test_df)
    print(f"  Original features: 9 -> Engineered features: {X_train.shape[1]}")
    print(f"  New features: {list(X_train.columns[9:])}")

    # --- Step 4: Model Training & Cross-Validation ---
    print("\n[4/5] Training and evaluating models...")

    stacking_model, base_estimators = build_stacking_model()

    # Evaluate individual models
    all_results = []
    for name, model in base_estimators:
        from sklearn.base import clone
        model_clone = clone(model)
        result = evaluate_model(model_clone, X_train, target, model_name=name)
        all_results.append(result)

    # Evaluate stacking ensemble
    from sklearn.base import clone
    stacking_clone = clone(stacking_model)
    stacking_result = evaluate_model(stacking_clone, X_train, target, model_name="Stacking Ensemble")
    all_results.append(stacking_result)

    # --- Step 5: Final Model & Predictions ---
    print("\n[5/5] Training final stacking model on full training set...")
    stacking_model.fit(X_train, target)
    test_preds = stacking_model.predict(X_test)

    # Final test metrics
    test_rmse = np.sqrt(mean_squared_error(test_targets, test_preds))
    test_mae = mean_absolute_error(test_targets, test_preds)
    test_r2 = r2_score(test_targets, test_preds)

    print(f"\n{'=' * 60}")
    print(f"  FINAL TEST SET RESULTS")
    print(f"{'=' * 60}")
    print(f"  Test RMSE:  {test_rmse:.4f}")
    print(f"  Test MAE:   {test_mae:.4f}")
    print(f"  Test R²:    {test_r2:.4f}")

    # Visualizations
    plot_results(test_targets, test_preds, "Stacking Ensemble")
    best_base = stacking_model.estimators_[0]  # ExtraTrees
    plot_feature_importance(best_base, list(X_train.columns))

    # Results summary table
    print(f"\n{'=' * 60}")
    print(f"  MODEL COMPARISON SUMMARY")
    print(f"{'=' * 60}")
    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values("rmse_mean")
    print(results_df.to_string(index=False))

    # Save the final model for the API
    joblib.dump(stacking_model, f"{output_dir}/melanoma_model.pkl")
    print(f"\n[SAVED] {output_dir}/melanoma_model.pkl for API deployment")

    print(f"\n[DONE] Pipeline complete! Check the 'outputs/' directory for visualizations.")
    return stacking_model, results_df


if __name__ == "__main__":
    model, results = main(output_dir="outputs")
