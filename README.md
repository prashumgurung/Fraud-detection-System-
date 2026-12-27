# Fraud Detection System

A machine learning project that predicts whether a mobile money transaction is fraudulent, with a Streamlit app to try it out. The data has 6,362,620 simulated transactions, of which only 0.13% are fraud.

## Model results (test set)

| Model | Precision | Recall | False alarms | Missed frauds |
|---|---|---|---|---|
| Logistic regression (baseline) | 2.2% | 93.9% | 101,499 | 151 |
| Random Forest (before tuning) | 13.1% | 98.5% | 16,142 | 36 |
| **Random Forest (tuned, threshold 0.8)** | **64.3%** | **91.5%** | **1,253** | **209** |

The tuned Random Forest is the final model. It raises far fewer false alarms than logistic regression, but misses more frauds.

## Key findings

- Fraud occurs only in `TRANSFER` and `CASH_OUT` transactions.
- 97.6% of frauds emptied the sender's account, compared with 42.7% of genuine transfers and cash-outs.
- `amount` is strongly right-skewed.
- The built-in rule flagged only 16 transactions, against 8,213 actual frauds.

## How to run

Use Python 3.13.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac or Linux
pip install -r requirements.txt
streamlit run fraud_detection.py
```

To retrain, place `AIML Dataset.csv` in a `Dataset/` folder (it is too large for GitHub) and run `Analysis.ipynb` from top to bottom.

## Project files

| File | Purpose |
|---|---|
| `Analysis.ipynb` | Data exploration, model training and evaluation |
| `fraud_detection.py` | Streamlit app |
| `Fraud_detection_pipeline.pkl` | Saved preprocessing and model |
| `requirements.txt` | Python packages |
| `DOCUMENTATION.md` | Full process documentation |

See [DOCUMENTATION.md](DOCUMENTATION.md) for the full process.