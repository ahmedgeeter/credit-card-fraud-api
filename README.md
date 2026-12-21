# Credit Card Fraud Detection API

Trains a fraud classifier on the public [credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and serves it with FastAPI. About 1 in 580 transactions in the data is fraud.

## Results

XGBoost was selected on validation data, then scored once on the newest 20% of transactions (56,746 rows, 74 frauds):

| Metric | Test | 95% interval |
|---|---|---|
| PR-AUC | 0.80 | 0.71 to 0.88 |
| ROC-AUC | 0.98 | 0.97 to 0.99 |
| Precision | 0.91 | 0.84 to 0.97 |
| Recall | 0.72 | 0.61 to 0.81 |

At the chosen threshold the model caught 53 of the 74 frauds, missed 21, and raised 5 false alarms.

PR-AUC is the main metric. With so few frauds, ROC-AUC looks high even when many alerts are wrong.

Models compared on validation data (57 frauds):

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| Logistic regression | 0.773 | 0.971 |
| Random forest | 0.766 | 0.948 |
| **XGBoost** | **0.784** | **0.979** |

The gaps between models are small compared with the uncertainty from 57 frauds, so this does not show that XGBoost is clearly better. Full numbers are in [`reports/metrics.json`](reports/metrics.json).

## How it is evaluated

1. Drop 1,081 repeated rows, so the same row cannot be in two splits.
2. Sort by time. The oldest 60% is for training, the next 20% for validation, the newest 20% for testing. A random split would let the model learn from transactions that happen after the ones it is tested on.
3. Pick the model by validation PR-AUC and the threshold by validation F1.
4. Score the test set once. The intervals come from 500 bootstrap samples.

## Limitations

- The data covers two days in September 2013, so it says little about newer fraud patterns.
- The features are anonymised PCA components, so predictions cannot be explained in business terms, and the API cannot score a raw transaction.
- The threshold treats precision and recall equally. A real system would use the cost of a missed fraud and of a false alarm.
- `risk_score` is not a calibrated probability.

## Run it

```bash
pip install -r requirements.txt
python -m src.download_data   # 150 MB, from TensorFlow's public copy
python -m src.train           # about a minute; writes models/ and reports/
uvicorn api.main:app --port 8000
```

Then open <http://localhost:8000/docs>. `POST /predict` takes `V1` to `V28` and `Amount`, and returns:

```json
{"fraud": false, "risk_score": 0.0001, "threshold": 0.4928, "model": "XGBoost"}
```

With Docker, train first and mount the model:

```bash
docker build -t fraud-api .
docker run -p 8000:8000 -v "$(pwd)/models:/app/models" fraud-api
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests use small made-up data, so they do not need the dataset.
