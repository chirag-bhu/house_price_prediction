# House Price Prediction Project

A beginner-friendly machine learning project to predict house prices using regression.

## What this project includes

- Synthetic housing dataset generator (so you can run it immediately)
- Data preprocessing pipeline (numeric scaling + categorical encoding)
- Model training (Linear Regression and Random Forest)
- Evaluation metrics (MAE, RMSE, R2)
- Saved model for reuse
- Prediction script for new house records

## Project structure

- `data/housing_data.csv` - training data (auto-generated if missing)
- `src/data_utils.py` - dataset generation/loading helpers
- `train.py` - train and evaluate models, save the best one
- `predict.py` - run predictions from a CSV file
- `models/house_price_model.joblib` - saved trained model

## Setup

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## Train

```bash
python train.py
```

This will generate `data/housing_data.csv` if it does not exist and save the best model to `models/house_price_model.joblib`.

## Predict

1. Create an input file, for example `data/new_houses.csv`:

```csv
size_sqft,bedrooms,bathrooms,age_years,distance_to_city_km,has_garage,neighborhood
1800,3,2,10,12,yes,suburban
2500,4,3,5,8,yes,urban
1400,2,1,20,18,no,rural
```

2. Run:

```bash
python predict.py --input data/new_houses.csv
```

## Notes

- Target column is `price`.
- If you have a real housing dataset, replace `data/housing_data.csv` but keep the same schema or update the feature list in scripts.
