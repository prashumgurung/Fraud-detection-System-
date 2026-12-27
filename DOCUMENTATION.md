# Fraud Detection System: Project Documentation

## 1. Objective

Classify each transaction as genuine (0) or fraud (1). This is binary classification.

## 2. Dataset

`AIML Dataset.csv` contains 6,362,620 simulated mobile money transactions and 11 columns.

| Column | Meaning |
|---|---|
| `step` | Time step of the simulation |
| `type` | CASH_IN, CASH_OUT, DEBIT, PAYMENT or TRANSFER |
| `amount` | Money moved |
| `nameOrig` | Account that started the transaction |
| `oldbalanceOrg`, `newbalanceOrig` | Its balance before and after |
| `nameDest` | Other account in the transaction |
| `oldbalanceDest`, `newbalanceDest` | Its balance before and after |
| `isFraud` | Target: 1 for fraud |
| `isFlaggedFraud` | Flag from a built-in rule |

8,213 transactions (0.13%) are fraud, so the classes are highly imbalanced.

## 3. Data cleaning and transformation

- No missing values and no duplicate rows were found.
- Dropped `step`, `nameOrig`, `nameDest` and `isFlaggedFraud` before modelling.
- Created `balanceDiffOrig` (old minus new) and `balanceDiffDest` (new minus old) for exploration. The model does not use them.
- Model features: `type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`.
- Numeric columns are scaled with `StandardScaler`. `type` is encoded with `OneHotEncoder(drop='first')`.

## 4. Exploratory data analysis

- CASH_OUT is the most common type, followed by PAYMENT, CASH_IN, TRANSFER and DEBIT.
- Fraud occurs only in TRANSFER and CASH_OUT.
- `amount` is strongly right-skewed (skewness about 31). The median is 74,872, the mean 179,862 and the maximum about 92.4 million.
- A `log1p` scale shows two peaks, largely reflecting different transaction types.
- 97.6% of frauds emptied the sender's account, compared with 42.7% of genuine TRANSFER and CASH_OUT transactions.
- About 1.3 million rows show a zero sender balance before and after while the receiver's balance changes. Only 25 are fraud.
- Negative `balanceDiffOrig` values are almost all CASH_IN, where the balance increases.
- `oldbalanceDest` and `newbalanceDest` are highly correlated (0.98). No numeric column has a strong linear correlation with `isFraud`.
- The built-in rule flagged only 16 transactions.

## 5. Model development

**Split:** 70% training and 30% testing, stratified on `isFraud`, with `random_state=42`.

**Pipeline:** preprocessing and the model are combined, so training and the app prepare data the same way.

**Baseline:** logistic regression with `class_weight='balanced'`.

**Random Forest:** 50 trees, maximum depth 12, balanced class weights.

**Tuning:** `RandomizedSearchCV` tried 8 of 18 combinations with 3-fold cross-validation, scored by average precision, on a stratified 10% sample of the training data.

The best result (depth 16, minimum leaf 1) scored 0.83 on validation folds and 1.00 on training folds, which suggests overfitting. A setting with the same validation score to two decimals was chosen: depth 16, minimum 10 rows per leaf, 50 trees.

**Threshold:** tested on a validation set taken from the training data.

| Threshold | Precision | Recall | False alarms | Missed |
|---|---|---|---|---|
| 0.50 | 0.28 | 0.99 | 2,948 | 15 |
| 0.70 | 0.50 | 0.96 | 1,100 | 47 |
| **0.80** | **0.65** | **0.91** | **565** | **105** |
| 0.90 | 0.84 | 0.84 | 183 | 185 |
| 0.95 | 0.94 | 0.77 | 57 | 265 |

0.8 was chosen as a balance between catching fraud and limiting false alarms.

## 6. Evaluation (test set: 1,908,786 transactions, 2,464 frauds)

Accuracy is misleading here, because predicting "genuine" every time would score 99.87%. Precision and recall are used instead.

| Model | Precision | Recall | False alarms | Missed |
|---|---|---|---|---|
| Logistic regression (0.5) | 2.2% | 93.9% | 101,499 | 151 |
| Random Forest before tuning (0.5) | 13.1% | 98.5% | 16,142 | 36 |
| Tuned Random Forest (0.8) | 64.3% | 91.5% | 1,253 | 209 |

Final confusion matrix:

| | Predicted genuine | Predicted fraud |
|---|---|---|
| Actually genuine | 1,905,069 | 1,253 |
| Actually fraud | 209 | 2,255 |

The final model greatly reduces false alarms, at the cost of missing more frauds than the other two.

## 7. Deployment

The pipeline is saved with `joblib` as `Fraud_detection_pipeline.pkl`. The Streamlit app loads it, takes the transaction details, calculates the fraud score and flags the transaction if the score is 0.8 or higher. It currently runs locally.

