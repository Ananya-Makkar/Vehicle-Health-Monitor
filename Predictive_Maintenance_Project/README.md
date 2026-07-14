# 🚗 Predictive Maintenance for Autonomous Vehicles

> **Machine learning system that predicts whether an autonomous vehicle requires maintenance based on real-time sensor data.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-red.svg)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.29%2B-ff4b4b.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Dataset](#dataset)
- [How to Run](#how-to-run)
- [Machine Learning Models](#machine-learning-models)
- [Evaluation Metrics](#evaluation-metrics)
- [Dashboard Features](#dashboard-features)
- [Architecture](#architecture)
- [Future Scope](#future-scope)
- [License](#license)

---

## 🎯 Project Overview

This project builds a production-ready **predictive maintenance system** for autonomous vehicles. It ingests sensor telemetry data, trains multiple classification models, and predicts the likelihood of mechanical failure — enabling proactive maintenance scheduling before costly breakdowns occur.

### Key Features

| Feature | Description |
|---------|-------------|
| 🔄 **Multi-dataset support** | AI4I 2020, NASA CMAPSS, Azure PM, or custom CSVs |
| 🤖 **4 ML models** | Logistic Regression, Decision Tree, Random Forest, XGBoost |
| ⚙️ **Auto best-model selection** | Evaluated by F1 score on held-out test set |
| 📊 **Interactive dashboard** | Streamlit app with dark mode and real-time predictions |
| 🔧 **Maintenance recommendations** | Risk level, RUL estimation, cost comparison |
| 📈 **Full evaluation suite** | Confusion matrix, ROC curves, feature importance |
| 📁 **Batch prediction** | Upload CSVs, predict entire fleets, export results |

---

## 🗂️ Project Structure

```
Predictive_Maintenance_Project/
│
├── README.md                   ← You are here
├── requirements.txt            ← Python dependencies
├── .gitignore
├── config.py                   ← All tunable parameters & paths
├── main.py                     ← CLI pipeline entry point
│
├── data/
│   ├── raw/                    ← Place raw CSV/TXT datasets here
│   ├── processed/              ← Auto-generated train/test splits
│   └── sample_dataset.csv      ← Synthetic AI4I 2020 clone (auto-generated)
│
├── notebooks/
│   ├── 01_EDA.ipynb            ← Exploratory data analysis
│   ├── 02_Model_Training.ipynb ← Step-by-step model training
│   └── 03_Model_Evaluation.ipynb ← Metrics, plots, comparison
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py          ← Multi-dataset loading + synthetic fallback
│   ├── preprocessing.py        ← Full cleaning & transformation pipeline
│   ├── feature_engineering.py  ← Domain-specific feature construction
│   ├── visualization.py        ← Matplotlib + Plotly chart library
│   ├── train.py                ← Model training, CV, hyperparameter tuning
│   ├── evaluate.py             ← Metrics computation & report generation
│   ├── predict.py              ← MaintenancePredictor inference engine
│   ├── utils.py                ← Helpers: RUL, risk level, cost estimation
│   └── logger.py               ← Rotating file + console logger
│
├── models/                     ← Saved .pkl model files (git-ignored)
├── reports/                    ← PNG charts + CSV accuracy report
│
├── app/
│   ├── streamlit_app.py        ← Main Streamlit dashboard (6 pages)
│   └── dashboard.py            ← Reusable dashboard UI components
│
└── tests/
    ├── test_preprocessing.py
    ├── test_training.py
    └── test_prediction.py
```

---

## ⚙️ Installation

### Prerequisites

- Python 3.11 or higher
- `pip` or `conda`

### Step 1 — Clone the repository

```bash
git clone https://github.com/your-username/predictive-maintenance-av.git
cd predictive-maintenance-av/Predictive_Maintenance_Project
```

### Step 2 — Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
.venv\Scripts\activate             # Windows
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

---

## 📦 Dataset

### Default: AI4I 2020 Predictive Maintenance Dataset

| Property | Value |
|----------|-------|
| Source | [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/AI4I+2020+Predictive+Maintenance+Dataset) |
| Rows | 10,000 |
| Features | 14 (6 used for ML) |
| Target | `Machine failure` (binary: 0/1) |
| Failure rate | ~3.4% |

**Sensor features used:**
- `Air temperature [K]`
- `Process temperature [K]`
- `Rotational speed [rpm]`
- `Torque [Nm]`
- `Tool wear [min]`
- `Type` (product grade: L / M / H)

### Switching datasets

Edit `config.py`:

```python
DATASET_NAME = "nasa_cmapss"   # or "azure" | "ai4i2020" | "custom"
```

Or use the CLI:

```bash
python main.py --dataset nasa_cmapss
python main.py --dataset custom --file data/raw/my_sensor_data.csv
```

For **custom CSVs**, update the `"custom"` entry in `config.COLUMN_CONFIG` to match your column names.

---

## 🚀 How to Run

### 1. Full training pipeline

```bash
python main.py
```

This runs: **Load → Preprocess → Feature Engineering → Train (4 models) → Evaluate → Save best model → Generate reports**

### 2. With hyperparameter tuning

```bash
python main.py --tune
```

### 3. Skip cross-validation (faster)

```bash
python main.py --no-cv
```

### 4. Load saved models (skip training)

```bash
python main.py --skip-train
```

### 5. Launch the interactive dashboard

```bash
streamlit run app/streamlit_app.py
```

Open http://localhost:8501 in your browser.

### 6. Run unit tests

```bash
pytest tests/ -v
pytest tests/ -v --cov=src --cov-report=html
```

### 7. Jupyter notebooks

```bash
jupyter notebook notebooks/
```

Open notebooks in order: 01 → 02 → 03.

---

## 🤖 Machine Learning Models

| Model | Key Parameters | Notes |
|-------|---------------|-------|
| **Logistic Regression** | C=1.0, max_iter=1000 | Baseline, fast, interpretable |
| **Decision Tree** | max_depth=10 | Visual, explainable, prone to overfitting |
| **Random Forest** | n_estimators=200, max_depth=15 | Best all-round performer |
| **XGBoost** | n_estimators=200, lr=0.1 | Typically highest AUC on imbalanced data |

All models are trained on the same preprocessed feature set and evaluated on a held-out 20% test split. The model with the highest **F1 score** is automatically selected as the best model and saved to `models/best_model.pkl`.

---

## 📊 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **Accuracy** | Overall correct predictions |
| **Precision** | Of predicted failures, how many are real |
| **Recall** | Of actual failures, how many are caught |
| **F1 Score** | Harmonic mean of precision and recall |
| **ROC-AUC** | Area under the receiver operating curve |
| **Confusion Matrix** | TP / FP / TN / FN breakdown |
| **Cross-Validation** | 5-fold stratified CV score distribution |

### Report artefacts

After running `python main.py`, the following are generated in `reports/`:

```
reports/
├── confusion_matrix.png      ← Best-model confusion matrix
├── feature_importance.png    ← Top-20 features by importance
├── roc_curve.png             ← Overlay ROC curves for all models
├── model_comparison.png      ← Side-by-side metric bar chart
└── accuracy_report.csv       ← Full metrics table (importable)
```

---

## 🖥️ Dashboard Features

The Streamlit dashboard (`streamlit run app/streamlit_app.py`) provides:

| Page | Features |
|------|----------|
| 🏠 **Home** | Project overview, model status, quick-start guide |
| 📊 **EDA & Visualisation** | Dataset stats, correlation heatmap, sensor timelines, histograms |
| 🤖 **Vehicle Prediction** | Enter sensor readings → risk gauge, RUL, cost analysis, action items |
| 📋 **Batch Prediction** | Upload CSV → fleet predictions, risk breakdown, downloadable results |
| 📈 **Model Comparison** | Metric leaderboard, ROC curves, confusion matrix, feature importance |
| 📜 **Prediction History** | Session log of all predictions with export |

---

## 🏗️ Architecture

```
Raw Sensors
     │
     ▼
DataLoader ──────── (AI4I / NASA / Azure / Custom CSV / Synthetic fallback)
     │
     ▼
Preprocessing ────── Drop → Deduplicate → Impute → Encode → Cap Outliers → Scale
     │
     ▼
Feature Engineering ─ Temp diff · Power · Wear rate · Interactions · Vibration proxy
     │
     ▼
Train / CV ──────── LogisticRegression │ DecisionTree │ RandomForest │ XGBoost
     │
     ▼
Evaluate ────────── Accuracy · Precision · Recall · F1 · ROC-AUC · CM · Report
     │
     ▼
Best Model ──────── Auto-selected by F1 → saved to models/best_model.pkl
     │
     ▼
MaintenancePredictor ── predict() · predict_proba() · predict_batch() · get_recommendation()
     │
     ▼
Streamlit Dashboard ── Single vehicle · Fleet batch · History · Charts
```

---

## 🔮 Future Scope

- [ ] **LSTM / GRU time-series models** for sequential sensor data
- [ ] **Anomaly detection** (Isolation Forest, Autoencoder) for unsupervised pre-screening
- [ ] **SHAP explainability** — per-prediction feature contribution waterfall charts
- [ ] **REST API** (FastAPI) for real-time inference integration with vehicle telemetry systems
- [ ] **MLflow experiment tracking** — model versioning and parameter logging
- [ ] **Kafka / MQTT streaming** — real-time sensor ingestion pipeline
- [ ] **Docker deployment** with `docker-compose.yml`
- [ ] **CI/CD pipeline** (GitHub Actions) — auto-test and auto-train on new data
- [ ] **Multi-class failure mode** classification (TWF / HDF / PWF / OSF / RNF)
- [ ] **Fleet dashboard** with geospatial vehicle map (Folium / Plotly Maps)

---

## 🛡️ License

This project is licensed under the **MIT License**.  
See [LICENSE](LICENSE) for details.

---

## 👤 Author

Built as a college major project and professional portfolio piece.  
Designed to demonstrate end-to-end machine learning engineering best practices.

---

*Star ⭐ this repo if you found it useful!*
