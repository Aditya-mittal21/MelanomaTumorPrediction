# Melanoma Tumor Size Prediction

A machine learning pipeline for predicting melanoma tumor size from clinical biomarker features using ensemble regression with stacking.

## Problem Statement

Melanoma is the most aggressive form of skin cancer. Early and accurate prediction of tumor size from clinical biomarkers can assist oncologists in treatment planning and prognosis assessment. This project builds a regression model to predict tumor size (in mm) from 9 clinical features.

## Dataset

The dataset contains **9 clinical biomarker features** and a continuous target variable (`tumor_size`):

| Feature | Description |
|---------|-------------|
| `mass_npea` | Mass of the non-proliferating epithelial area |
| `size_npear` | Size of the non-proliferating epithelial area region |
| `malign_ratio` | Ratio of malignant cells to total cells |
| `damage_size` | Size of the damaged tissue area |
| `exposed_area` | Total exposed surface area of the tumor |
| `std_dev_malign` | Standard deviation of malignancy markers |
| `err_malign` | Error in malignancy measurement |
| `malign_penalty` | Penalty score for malignancy severity |
| `damage_ratio` | Ratio of damaged to total tissue |

**Target:** `tumor_size` — Size of the melanoma tumor (mm)

## Approach

### 1. Exploratory Data Analysis
- Distribution analysis of all features and the target variable
- Correlation heatmap to identify feature relationships
- Feature-target scatter plots to detect nonlinear patterns

### 2. Feature Engineering (14 new features)
Domain-informed interaction features derived from clinical biomarkers:
- **Malignancy interactions:** `penalty_err_diff`, `damage_malign_ratio_diff`
- **Normalized ratios:** `penalty_per_std`, `mass_per_area`, `area_per_mass`
- **Error-normalized features:** `err_per_std`, `std_per_area`, `err_per_area`
- **Log transformation:** Applied to `exposed_area` to reduce skewness

### 3. Model Training
Four ensemble regressors with Bayesian-optimized hyperparameters:

| Model | CV RMSE |
|-------|---------|
| ExtraTrees Regressor | ~3.67 |
| Random Forest | ~3.81 |
| LightGBM | ~3.82 |
| XGBoost | ~4.03 |
| **Stacking Ensemble** | **~3.60** |

### 4. Stacking Ensemble
- **Base estimators:** ExtraTrees, RandomForest, XGBoost, LightGBM
- **Meta-learner:** Ridge Regression
- **Cross-validation:** 5-Fold CV for both base models and stacking

## 5. REST API Deployment
The trained Stacking Ensemble is deployed using **FastAPI**. The backend exposes a `/predict` endpoint that takes raw JSON clinical data, performs the identical feature engineering pipeline, and returns the real-time tumor size prediction. Data validation is handled via **Pydantic**.

## 6. Clinical Diagnostics Web UI
A full-stack implementation! The FastAPI server serves a sleek, premium, dark-mode web dashboard natively.
- **Aesthetic:** High-tech Cyberpunk/Industrial Gold theme with glassmorphic borders and real-time animations.
- **Functionality:** Users can input clinical biomarkers into the UI. Vanilla JavaScript automatically queries the `/predict` API endpoint and displays a dynamically scaling, glowing tumor visualizer and precise measurements.

## Tech Stack

- **Python 3.10+**
- **FastAPI / Uvicorn** — REST API framework and ASGI server
- **Pydantic** — Data validation
- **scikit-learn** — Model training, stacking, evaluation
- **XGBoost** — Gradient boosting regressor
- **LightGBM** — Light gradient boosting regressor
- **Pandas / NumPy** — Data manipulation
- **Matplotlib / Seaborn** — Visualization

## Project Structure

```
MelanomaTumorPrediction/
├── melanoma_prediction.py    # Full ML pipeline
├── server.py                 # FastAPI REST API Backend
├── requirements.txt          # Dependencies
├── README.md                 # Documentation
├── frontend/
│   └── index.html            # Premium Glassmorphic Web Dashboard UI
└── outputs/                  # Generated visualizations and saved model
    ├── melanoma_model.pkl    # Serialized Stacking Ensemble
    ├── 01_target_distribution.png
    ├── 02_correlation_heatmap.png
    ├── 03_feature_distributions.png
    ├── 04_feature_vs_target.png
    ├── 05_stacking_ensemble_results.png
    └── 06_feature_importances.png
```

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full ML pipeline to train the model and generate visualizations
python melanoma_prediction.py

# Start the FastAPI Backend Server
uvicorn server:app --reload
```

Once the server is running, open your browser and visit **`http://localhost:8000/`** to use the beautiful Clinical Diagnostics Web Dashboard! You can also visit `http://localhost:8000/docs` to interact with the auto-generated Swagger UI.

## Results

The stacking ensemble achieves the best performance by combining predictions from four diverse base models. The Ridge meta-learner learns optimal weights for combining base model predictions, reducing variance and improving generalization.

## Author

**Aditya Mittal** — B.Tech Bioengineering, IIT Mandi
