# Credit Card Fraud Detection System

## Project Overview

This project develops an end-to-end machine learning classification system for detecting fraudulent credit card transactions.

Credit card fraud detection presents a significant machine learning challenge because fraudulent transactions represent only a very small proportion of total transactions.

The project addresses this class imbalance problem by applying resampling techniques, comparing multiple classification algorithms, optimizing prediction thresholds, and interpreting model predictions using SHAP.

The primary objective is to identify fraudulent transactions while maintaining a reasonable balance between fraud detection and false-positive predictions.

## Project Objectives

- Detect fraudulent transactions in a highly imbalanced dataset.
- Address class imbalance using appropriate machine learning techniques.
- Compare multiple classification algorithms.
- Optimize model performance through precision-recall trade-offs.
- Reduce missed fraudulent transactions while controlling false positives.
- Improve model interpretability using SHAP.

## Dataset

**Source:** Kaggle — Credit Card Fraud Detection Dataset.

The dataset contains European credit card transactions recorded over two days in September 2013.

### Dataset Summary

| Attribute | Value |
|---|---:|
| Total Transactions | 284,807 |
| Fraudulent Transactions | 492 |
| Fraud Rate | 0.172% |
| Normal Transactions | 284,315 |

### Features

- **V1–V28:** PCA-transformed numerical features.
- **Time:** Seconds elapsed between transactions.
- **Amount:** Transaction amount.
- **Class:** Target variable (1 = Fraud, 0 = Normal).

The dataset is highly imbalanced, making accuracy alone an unsuitable measure of model performance.

## Project Workflow

### 1. Exploratory Data Analysis (EDA)

- Examined the distribution of fraudulent and legitimate transactions.
- Analysed feature distributions.
- Investigated correlations between numerical features.
- Visualised class imbalance using charts.

### 2. Data Preparation

- Performed stratified train-test splitting.
- Ensured that the test dataset retained the original class distribution.
- Prepared features for model training.
- Maintained separation between training and test data to reduce data leakage.

### 3. Baseline Model

Logistic Regression with class weighting was implemented as a baseline classification model.

The baseline highlighted the difficulty of identifying fraudulent transactions while maintaining high precision in a severely imbalanced dataset.

### 4. Handling Class Imbalance and Model Development

SMOTE (Synthetic Minority Over-sampling Technique) was applied to the training data to address class imbalance.

The following models were evaluated:

- Logistic Regression
- Random Forest
- XGBoost

### 5. Classification Threshold Optimization

The classification threshold was adjusted to **0.8** to investigate the trade-off between fraud detection and false-positive predictions.

Rather than relying exclusively on the default classification threshold, this approach allowed the final model to prioritize high-confidence fraud predictions.

The threshold was evaluated using:

- Precision
- Recall
- F1-score

### 6. Model Evaluation

The models were evaluated using metrics suitable for imbalanced classification:

- **Precision:** Proportion of predicted fraudulent transactions that were actually fraudulent.
- **Recall:** Proportion of actual fraudulent transactions correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Measures the model's ability to distinguish between fraudulent and legitimate transactions.
- **PR-AUC:** Evaluates the precision-recall trade-off and is particularly useful for highly imbalanced classification problems.

## Model Performance Comparison

The following results were obtained using a classification threshold of 0.8.

| Model | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.24 | 0.89 | 0.38 | 0.97 | 0.71 |
| Random Forest | 0.95 | 0.79 | 0.86 | 0.97 | 0.88 |
| XGBoost | 0.91 | 0.82 | 0.86 | 0.98 | 0.8788 |

## Final Model Selection

**Selected Model: XGBoost**

XGBoost was selected as the final model based on the following results:

- Highest ROC-AUC of 0.98.
- Highest PR-AUC of 0.8788.
- Recall of 0.82, indicating that approximately 82% of actual fraudulent transactions were detected in the evaluation set.
- F1-score of 0.86, demonstrating a strong balance between precision and recall.

Although Random Forest achieved slightly higher precision, XGBoost provided stronger recall and marginally better overall ranking performance.

The final selection reflects the project's emphasis on detecting fraudulent transactions while maintaining a reasonable level of precision.

## Business Relevance

Fraud detection systems can help financial institutions:

- Identify potentially fraudulent transactions.
- Reduce exposure to financial losses.
- Support transaction monitoring and investigation.
- Balance fraud detection against unnecessary transaction restrictions.
- Improve the efficiency of fraud investigation teams.

At the selected threshold, the model achieved 91% precision and 82% recall.

These results indicate that the model identified a substantial proportion of fraudulent transactions while maintaining a relatively high proportion of correct fraud predictions.

Actual operational performance would depend on transaction volume, fraud prevalence, investigation capacity, and the financial cost of false-positive and false-negative decisions.

## Model Explainability Using SHAP

SHAP (SHapley Additive Explanations) was used to interpret model predictions and investigate the contribution of individual features.

### Key Findings

The most influential features identified included:

- V14
- V4
- V12
- V10

These features are PCA-transformed variables that capture patterns in the original transaction data.

SHAP analysis helped provide insight into how the model used these features when generating fraud predictions.

### Why Explainability Matters

Model explainability can support:

- Better understanding of model behaviour.
- Investigation of influential features.
- Communication of model predictions to stakeholders.
- Further assessment of potential model limitations.

## Key Learnings

- Accuracy can be misleading when working with highly imbalanced datasets.
- Precision-recall analysis is important in fraud detection.
- SMOTE can help address minority-class representation during model training.
- Classification threshold optimization influences fraud detection and false-positive rates.
- XGBoost achieved the strongest overall ranking performance among the evaluated models.
- SHAP provides useful insight into model prediction behaviour.

## Technology Stack

- **Programming:** Python
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Imbalanced Learning:** Imbalanced-learn (SMOTE)
- **Explainable AI:** SHAP
- **Visualisation:** Matplotlib, Seaborn

## Project Structure

```text
fraud-detection/
│
├── data/
├── notebooks/
│   └── fraud_detection.ipynb
├── models/
├── reports/
└── README.md
```

## Future Improvements

- Advanced hyperparameter optimization using GridSearchCV or Optuna.
- Cost-sensitive learning.
- Probability calibration.
- Temporal feature engineering.
- Real-time fraud detection API using FastAPI.
- Model deployment using Docker and cloud infrastructure.
- Continuous model monitoring and performance evaluation.

## Conclusion

This project demonstrates the application of machine learning techniques to credit card fraud detection in a highly imbalanced dataset.

By combining SMOTE, model comparison, threshold optimization, and SHAP explainability, the project developed an XGBoost model that achieved a PR-AUC of 0.8788, ROC-AUC of 0.98, and recall of 0.82.

The findings highlight the importance of selecting appropriate evaluation metrics and balancing fraud detection performance against false-positive predictions.

The resulting model serves as an analytical prototype that could be further validated and developed for practical fraud monitoring applications.

## Author

**Chibueze S. Imediegwu**

Data Scientist | Machine Learning Engineer

