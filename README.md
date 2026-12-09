# Freight Rate Prediction Challenge

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

In VS Code, select `.venv/bin/python` as the Python interpreter.

## Run the project

```bash
python src/eda.py
python src/train.py
python src/train_final.py
python src/predict.py
python src/train_december_model.py
python src/predict_december.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The final files are:
- `validation_predictions.csv`
- `data/december_chart_inputs.csv`
- `scorer_results/candidate_december.png`

## Validation strategy

Train on January–September 2025 and validate on October 2025. This is a chronological holdout designed to prevent future-to-past leakage.

## Data-quality treatment

- Non-positive `weight` is treated as invalid/missing.
- Missing numeric fields are median-imputed from the training data.
- No target values are imputed.

## Model

CatBoostRegressor is used for nonlinear regression with categorical route/location/equipment variables.

The final validation model uses all variables available in `validation.csv`.

The December chart uses a chart-compatible model containing only fields present in `december_chart_inputs.csv`.

## Scoring

The supplied `score.py` validates the required 12,000 prediction IDs, positive rates, December dates and fixed December inputs, then generates the required chart.
