# Predicting Customer Churn in Telecommunications

Linear versus ensemble machine learning on the IBM Telco Customer Churn dataset: **Logistic Regression** and **Random Forest**, trained on PCA-reduced features.

**Author:** Mohamed Aslam · Student ID 448820717
College of Computer Science, King Khalid University, Abha, Saudi Arabia

## Overview

Customer churn is a major revenue problem for telecom companies. This project:

1. Explores demographic, account and service patterns linked to churn (EDA).
2. Cleans, encodes and scales the data (7,032 customers, 30 input features + 1 target).
3. Splits the data 80/20 (stratified) and fits **PCA on the training set only**, reducing 30 features to 17 components (95% of variance).
4. Trains Logistic Regression and Random Forest and compares them with 5-fold cross-validation and a held-out test set.

## Results

Test set: 1,407 customers (1,033 non-churn, 374 churn).

| Model | 5-fold CV accuracy | Test accuracy | Churn precision | Churn recall | Churn F1 |
|---|---|---|---|---|---|
| Logistic Regression | 80.09% | 79.53% | 0.64 | 0.53 | 0.58 |
| Random Forest | 79.18% | 77.83% | 0.61 | 0.47 | 0.53 |

Logistic Regression performed better than Random Forest on every measure above, including recall on the churn class.

## Repository structure

```
customer-churn-prediction/
├── README.md
├── requirements.txt
├── google_colab/        google_colab with the full code
├── report/           IEEE-format project report (.docx and .pdf)
├── slides/           Presentation slides
├── results/figures/  Charts used in the report
└── docs/screenshots/ Screenshots of the code and outputs, in pipeline order
```

## Dataset

[Telco Customer Churn (Kaggle, by blastchar)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers, 21 columns. The dataset is not stored in this repository. Download it from Kaggle and set the file path in the first code cell of the notebook.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook google_colab/
```

Open the notebook, point `pd.read_csv(...)` to your copy of the dataset, and run all cells from top to bottom.

## Method notes

- Rows with a blank `TotalCharges` (11 customers with zero tenure) are removed.
- Binary columns are label-encoded; multi-category columns are one-hot encoded with `drop_first=True`.
- `tenure`, `MonthlyCharges` and `TotalCharges` are standardized with `StandardScaler`.
- PCA (`n_components=0.95`, `random_state=42`) is fitted on the training set only and then applied to the test set.
- Logistic Regression uses `max_iter=1000`; Random Forest uses `n_estimators=100`, `random_state=42`.
- Cross-validation runs on the PCA-transformed training data only.
- Limitation: scaling is applied before the train/test split; only PCA is fitted strictly on the training data. See the report for details.

## Report

The full report is in [`report/`](report/) as `Churn_Report_IEEE.docx` and `Churn_Report.pdf`.
