# Fuzzy Inference for House Price Estimation (Mamdani vs Sugeno)

Estimate house prices from lot area, living area and number of facilities using fuzzy inference, and compare against linear regression and random forest on a held-out test set.

Dataset: [Housing Prices Dataset on Kaggle](https://www.kaggle.com/datasets/alphaepsilon/housing-prices-dataset) (`train.csv`, 1,460 houses).

## What is in the notebook
- Fuzzy engine written in plain NumPy (no scikit-fuzzy).
- Audit of the original coursework model: wrong membership width, a duplicated rule (R23), a Sugeno implementation that never ran.
- Data-driven rebuild: quantile membership functions, rules learned from data, zero- and first-order Sugeno.
- Train/test evaluation (RMSE, MAE, R2) against baselines, plus control-surface plots.

## Run
1. `pip install -r requirements.txt`
2. Put `train.csv` next to the notebook (or configure Kaggle credentials via environment variables, never in the notebook).
3. Run all cells.

## Credit
Started as team coursework for Fuzzy Logic (ITS Surabaya, 2022) by Vira Varicha Rahmatya, Azaria Dhea Rismaya, Za'imatul 'Arifah and Ahmad Hisbu Zakiyudin. This version was rebuilt and extended by [your name].
