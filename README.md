
# Loan Prediction Classification Project

## Project Overview

This project predicts whether a loan application will be approved or not, based on applicant information. It is a binary classification problem commonly used in banking and credit-risk evaluation.

The objectives are:

* Preprocess and clean the dataset
* Train classification models (Logistic Regression and Random Forest)
* Evaluate model performance using standard metrics
* Analyze feature importance and threshold effects

---

## Dataset

The dataset contains the following features:

* **Gender**
* **Married**
* **Dependents**
* **Education**
* **Self_Employed**
* **ApplicantIncome**
* **CoapplicantIncome**
* **LoanAmount**
* **Loan_Amount_Term**
* **Credit_History**
* **Property_Area**

**Target variable:**

* `Loan_Status` (1 = Approved, 0 = Not Approved)

---

## Data Preprocessing

* Missing values in numerical features (e.g., `LoanAmount`) were filled with the median.
* Categorical missing values were filled with the mode.
* Label encoding was applied to categorical features.
* Features were standardized for Logistic Regression.
* `Loan_ID` was dropped to prevent irrelevant feature influence.

Train-test split:

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
```

---

## Models Implemented

### Logistic Regression

* Baseline model for binary classification
* Prediction probabilities were used for threshold analysis
* Default threshold: 0.5

### Random Forest Classifier

* Handles non-linear relationships
* Reduces overfitting through ensemble learning
* Feature importance was analyzed

---

## Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1-Score
* Confusion Matrix

**Logistic Regression Performance (Threshold 0.5)**

```
Accuracy: 0.79

Confusion Matrix:
[[18 25]
 [ 1 79]]

Classification Report:
              precision    recall  f1-score   support
           0       0.95      0.42      0.58        43
           1       0.76      0.99      0.86        80
```

**Random Forest Performance**

```
Accuracy: 0.78

Confusion Matrix:
[[18 25]
 [ 2 78]]

Classification Report:
              precision    recall  f1-score   support
           0       0.90      0.42      0.57        43
           1       0.76      0.97      0.85        80
```

**Interpretation:**

* Both models show high recall for approved loans (class 1).
* Both models underperform in detecting rejected loans (class 0) due to class imbalance.
* Logistic Regression has higher precision for rejected loans.
* Feature importance in Random Forest highlights `Credit_History`, `ApplicantIncome`, and `LoanAmount` as key predictors.

---

## Feature Importance (Random Forest)

| Feature           | Importance |
| ----------------- | ---------- |
| Credit_History    | 0.2494     |
| ApplicantIncome   | 0.1523     |
| LoanAmount        | 0.1499     |
| CoapplicantIncome | 0.0878     |
| Property_Area     | 0.0483     |
| Loan_Amount_Term  | 0.0478     |
| Dependents        | 0.0406     |
| Married           | 0.0231     |
| Education         | 0.0200     |
| Gender            | 0.0177     |
| Self_Employed     | 0.0150     |

> Note: `Loan_ID` was removed before training as it is an identifier and has no predictive value.

---

## Threshold Analysis (Logistic Regression)

| Threshold | TN | FP | FN | TP |
| --------- | -- | -- | -- | -- |
| 0.5       | 18 | 25 | 1  | 79 |
| 0.6       | 18 | 25 | 1  | 79 |
| 0.7       | 22 | 21 | 8  | 72 |
| 0.8       | 30 | 13 | 26 | 54 |

* Higher thresholds increase precision but reduce recall for approved loans.
* This helps balance risk vs. approval rate depending on business requirements.

---

## How to Run the Project

1. Clone the repository:

```bash
git clone https://github.com/RohithMaggekavalKrishna/loan-prediction-classification.git
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Open the Jupyter notebook:

```bash
jupyter notebook
```

---

## Future Improvements

* Hyperparameter tuning using GridSearchCV or RandomizedSearchCV
* Use SMOTE or other methods to handle class imbalance
* Test additional models like XGBoost or LightGBM
* Deploy as an interactive web application

---

## Author

Rohith Maggekaval Krishna
MS in Computer Science
GitHub: [https://github.com/RohithMaggekavalKrishna](https://github.com/RohithMaggekavalKrishna)


