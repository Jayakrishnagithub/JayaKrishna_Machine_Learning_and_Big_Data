# Nigerian Financial Fraud Detection — PySpark ML Pipeline

> **Author:** Jaya Krishna Putchakayala  
> **Platform:** Google Colab + Google Drive  
> **Dataset:** [Nigerian Financial Transactions and Fraud Detection Dataset](https://huggingface.co/datasets/electricsheepafrica/Nigerian-Financial-Transactions-and-Fraud-Detection-Dataset) (HuggingFace)

---

## Project Overview

This project builds an end-to-end, distributed machine learning pipeline for **fraud detection** on large-scale Nigerian financial transaction data using **Apache PySpark**. The pipeline covers data ingestion, feature engineering, model training with multiple classifiers, and comprehensive evaluation including scalability analysis.

---

## Dataset

| Property | Value |
|---|---|
| Source | HuggingFace (`electricsheepafrica`) |
| Total Records | 5,000,000 |
| Features | 45 columns |
| Fraud Records | 179,553 (3.59%) |
| Non-Fraud Records | 4,820,447 (96.41%) |
| Imbalance Ratio | 1:26 |

Key columns include `transaction_type`, `merchant_category`, `amount_ngn`, `device_used`, `payment_channel`, `sender_persona`, `velocity_score`, `geo_anomaly_score`, `spending_deviation_score`, `bvn_linked`, and many more.

---

## Repository Structure

```
├── 1_Data_Ignestion_JayaKrishna.ipynb       # Data ingestion & cleaning
├── 2_Feature_Enginerrring_JayaKrishna.ipynb # Feature engineering & balancing
├── 3_Model_Training_JayaKrishna.ipynb       # Model training & comparison
├── 4_Evaluation_JayaKrishna.ipynb           # Evaluation, plots & scaling analysis
├── README.md
└── environment.yml
```

Google Drive output structure (under `MyDrive/Jayakrishnaputchakayala/`):
```
├── raw_data/
│   └── fraud_data.csv
├── processed_data/
│   ├── fraud_parquet/          # Cleaned parquet after ingestion
│   └── feature_engineered/    # Balanced, feature-engineered parquet
├── models/
│   ├── logistic_regression/
│   ├── random_forest/
│   ├── decision_tree/
│   ├── gradient_boosted_trees/
│   ├── random_forest_cv_tuned/
│   └── best_model/            # Best model by AUC-ROC (GBT)
└── results/
    ├── csv/                   # CSVs ready for Tableau
    └── plots/                 # PNG visualisations
```

---

## Pipeline Notebooks

### Notebook 1 — Data Ingestion (`1_Data_Ignestion_JayaKrishna.ipynb`)

- Installs `pyspark`, `huggingface_hub`, `datasets`, `pyarrow`.
- Initialises a SparkSession (4 GB executor & driver memory, 200 shuffle partitions).
- Downloads the dataset from HuggingFace via the `datasets` library and converts it to a Pandas DataFrame.
- Saves the raw data as CSV to Google Drive.
- Reads the CSV back into Spark, prints the schema (45 columns), and audits null values.
- Handles missing data:
  - Drops columns with >30% missing values (`fraud_type` dropped).
  - Fills numeric nulls with column mean.
  - Fills string nulls with `"Unknown"`.
  - Fills boolean nulls with `False`.
- Writes the cleaned dataset to **Parquet (Snappy)** for downstream notebooks.

### Notebook 2 — Feature Engineering (`2_Feature_Enginerrring_JayaKrishna.ipynb`)

- Loads the cleaned parquet and re-audits nulls.
- Removes **data leakage columns**: `transaction_id`, `sender_account`, `receiver_account`, `ip_address`, `device_hash`, `location`, `merchant_fraud_rate`, `persona_fraud_risk`, `location_fraud_risk`, `channel_risk_score`.
- Converts the boolean `is_fraud` label to integer (0/1).
- **Temporal features** extracted from `timestamp`: `hour`, `day`, `month`, `day_of_week`, `is_weekend`.
- **Engineered features** created:
  | Feature | Formula |
  |---|---|
  | `amount_per_time` | `amount_ngn / (time_since_last_transaction + 1)` |
  | `velocity_geo_interaction` | `velocity_score × geo_anomaly_score` |
  | `deviation_ratio` | `spending_deviation_score / (amount_ngn + 1)` |
  | `transaction_intensity` | `amount_ngn × velocity_score` |
  | `log_amount` | `log1p(amount_ngn)` |
  | `txn_per_device` | `user_txn_count_total / (device_seen_count + 1)` |
  | `ip_txn_ratio` | `user_txn_count_total / (ip_seen_count + 1)` |
  | `amount_vs_avg` | `amount_ngn − user_avg_txn_amt` |
  | `amount_zscore` | `(amount_ngn − user_avg_txn_amt) / (user_std_txn_amt + 1)` |
- **Class balancing** via undersampling: non-fraud rows are down-sampled to achieve a ~1:3 fraud-to-non-fraud ratio.
  - Balanced dataset: 179,553 fraud + 538,995 non-fraud = **718,548 total rows**, 46 columns.
- Saves the balanced dataset as Parquet (Snappy).

### Notebook 3 — Model Training (`3_Model_Training_JayaKrishna.ipynb`)

- Loads the feature-engineered parquet (718,548 rows, 46 columns).
- Encodes string columns with `StringIndexer`, assembles features with `VectorAssembler`, and scales with `StandardScaler`.
- **Train/Validation/Test split:** 70% / 10% / 20% (stratified random split, seed=42).
  | Split | Rows |
  |---|---|
  | Train | ~503,000 |
  | Validation | ~71,965 |
  | Test | ~143,435 |
- Trains four classifiers:
  | Model | Key Hyperparameters |
  |---|---|
  | Logistic Regression | maxIter=100, regParam=0.01, elasticNetParam=0.0 |
  | Random Forest | numTrees=50, maxDepth=7, maxBins=64, featureSubsetStrategy="sqrt" |
  | Decision Tree | maxDepth=7, maxBins=64, minInstancesPerNode=10 |
  | Gradient Boosted Trees | maxIter=20, maxDepth=5, stepSize=0.1, subsamplingRate=0.8 |
- Also runs a **CrossValidator** (2-fold) on Logistic Regression over `regParam ∈ {0.01, 0.1}` and `maxIter ∈ {50, 100}`.
- **Best model by AUC-ROC: Gradient Boosted Trees (AUC-ROC = 0.6004).**
- All models and results CSV are saved to Google Drive.

#### Model Comparison Summary (Test Set)

| Model | Accuracy | F1 | AUC-ROC | AUC-PR | Training Time |
|---|---|---|---|---|---|
| Logistic Regression | 0.7503 | 0.6434 | 0.5734 | 0.2841 | 152 s |
| Random Forest | 0.7504 | 0.6433 | 0.5997 | 0.2999 | 170 s |
| Decision Tree | 0.7502 | 0.6442 | 0.5922 | 0.2897 | 42 s |
| **Gradient Boosted Trees** | **0.7503** | **0.6437** | **0.6004** | **0.2983** | 456 s |
| LR (CV Tuned) | 0.7503 | 0.6434 | 0.5770 | 0.2847 | 740 s |

### Notebook 4 — Evaluation (`4_Evaluation_JayaKrishna.ipynb`)

- Reloads all saved models and rebuilds the preprocessing pipeline.
- **Full evaluation metrics** per model: Accuracy, F1, Precision, Recall, Specificity, AUC-ROC, AUC-PR, MCC, and the full confusion matrix (TP/FP/FN/TN).
- **Visualisations generated and saved:**
  - `model_comparison.png` — Accuracy, F1, AUC-ROC, AUC-PR bar charts
  - `confusion_matrices.png` — Side-by-side confusion matrices for all models
  - `roc_curves.png` — ROC curves for all models
  - `precision_recall_curves.png` — Precision-Recall curves for all models
  - `feature_importance.png` — Top 15 feature importances (Random Forest)
  - `learning_curves.png` — Train vs Test AUC-ROC at varying training sizes (Decision Tree)
  - `strong_weak_scaling.png` — Strong and weak scaling analysis (2–16 partitions)
  - `scalability_analysis.png` — Training time and AUC-ROC vs dataset size
  - `class_distribution.png` — Bar chart and pie chart of class balance
- All plots are also exported as **CSVs** for Tableau dashboards.

#### Top Feature Importances (Random Forest)

| Rank | Feature | Importance |
|---|---|---|
| 1 | `amount_per_time` | 0.5028 |
| 2 | `time_since_last_transaction` | 0.2719 |
| 3 | `txn_per_device` | 0.0327 |
| 4 | `user_txn_count_total` | 0.0233 |
| 5 | `avg_gap_between_txns` | 0.0144 |

#### Scalability Findings

- **Learning curves:** AUC-ROC plateaus around 0.592–0.594 regardless of training set size, indicating the model is data-stable.
- **Strong scaling:** Training time remains roughly constant (6–8 s) across 2–16 partitions on the Colab single-node setup.
- **Weak scaling:** Training time increases sub-linearly from ~4 s (50K rows) to ~7 s (200K rows) as data and partitions scale together.

---

## Setup & Usage

### Prerequisites

- Google Colab (recommended) or a local environment with Java 11+ for Spark
- Google Drive for persistent storage
- HuggingFace access (unauthenticated works for public datasets; set `HF_TOKEN` for higher rate limits)

### Running the Pipeline

Run the notebooks **in order**:

```
1_Data_Ignestion_JayaKrishna.ipynb
2_Feature_Enginerrring_JayaKrishna.ipynb
3_Model_Training_JayaKrishna.ipynb
4_Evaluation_JayaKrishna.ipynb
```

Each notebook mounts Google Drive automatically and reads/writes from:
```
/content/drive/MyDrive/Jayakrishnaputchakayala/
```

### Installing Dependencies (in Colab)

```bash
pip install pyspark huggingface_hub datasets pyarrow
```

Or use the provided `environment.yml` for a local conda setup.

---

## Key Design Decisions

- **Parquet + Snappy** compression is used throughout for fast Spark I/O.
- **Leaky columns** (pre-computed risk scores, IDs, raw location) are excluded to prevent data leakage.
- **Undersampling** (3:1 non-fraud:fraud) was chosen over oversampling to keep compute manageable at 5M rows.
- **StandardScaler** (no mean centering, unit std) is applied to support Logistic Regression convergence.
- **`handleInvalid="skip"`** in VectorAssembler silently drops rows with remaining nulls post-imputation.

---

## Known Issues

- The **Logistic Regression model** fails during evaluation in Notebook 4 with a `BLAS vector size mismatch` error. This is caused by the evaluation pipeline rebuilding its preprocessing independently (44 features) vs. the training pipeline (41 features). Ensure the same `StringIndexer` pipeline model is reused across training and evaluation to avoid this.
- Strong scaling results show limited speedup on a single Colab node — true multi-node scaling requires a distributed cluster.
