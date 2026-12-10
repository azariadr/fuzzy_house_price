# Fuzzy Inference for House Price Estimation (Mamdani vs Sugeno)

Estimate house prices from lot area, living area and a third house feature (number of facilities or overall quality) using fuzzy inference systems, and compare them with linear regression and random forest.

Dataset: [Housing Prices Dataset on Kaggle](https://www.kaggle.com/datasets/alphaepsilon/housing-prices-dataset) (`train.csv`, 1,460 houses).

## What is in the notebook
1. A fuzzy-inference library in plain NumPy: trapezoidal membership functions, a 27-rule base, Mamdani and Sugeno (zero- and first-order) inference, wrapped as a scikit-learn estimator.
2. Membership functions and rules learned from the data (quantile-based terms, rules chosen by training-set support).
3. 5-fold cross-validation on the training set comparing two feature sets (`Facilities` vs `OverallQual`), equal-width vs quantile membership functions, and centroid vs centre-average defuzzification.
4. Grid-search tuning (cross-validation on the training set only) of the term centres, minimum rule support and ridge strength, with a tuned random forest as a fair baseline.
5. A single evaluation on a held-out test set, plus the learned rule table, membership-function plots, control surfaces and a worked example of one prediction.

## Results
Feature set: `LotArea`, `GrLivArea`, `OverallQual`. Held-out test set (292 houses), models tuned with 5-fold cross-validation on the training set only.

| Model | RMSE | MAE | R2 |
|---|---|---|---|
| Mean baseline | 87,619 | 62,576 | -0.001 |
| Linear regression | 43,501 | 27,635 | 0.753 |
| Random forest (tuned) | 38,494 | 24,515 | 0.807 |
| Mamdani (tuned) | 49,713 | 28,889 | 0.678 |
| Sugeno-0 (tuned) | 51,767 | 29,323 | 0.651 |
| Sugeno-1 (tuned) | 38,685 | 23,842 | 0.805 |

Findings
- **Feature choice mattered most.** Swapping `Facilities` for `OverallQual` raised cross-validated R2 from 0.52 to 0.76 for Sugeno-1 and from 0.48 to 0.71 for linear regression.
- **First-order Sugeno matches a tuned random forest** (R2 0.805 vs 0.807, and a slightly lower MAE) while staying a readable rule base with smooth control surfaces. The difference between them is within cross-validation noise.
- **Mamdani needs centre-average defuzzification.** With centroid defuzzification, the wide outer price terms pull outputs towards a floor and ceiling (cross-validated R2 below zero). Centre-average lifts it to 0.63 (before tuning).
- **Data-driven (quantile) membership functions beat equal-width ones**, most clearly for Mamdani (0.16 to 0.63) and Sugeno-0 (0.37 to 0.68).
- **Limitations.** All models under-predict the few houses above about 400k. Mamdani cannot predict above the representative value of its top price term. Results come from one test split of 292 houses.

## Run
1. `pip install -r requirements.txt`
2. Put `train.csv` next to the notebook (or configure Kaggle credentials via environment variables, never in the notebook).
3. Run all cells (about a minute).

## Credit
Started as a team project for the Fuzzy Logic course (ITS Surabaya, 2022) by Vira Varicha Rahmatya, Azaria Dhea Rismaya, Za'imatul 'Arifah and Ahmad Hisbu Zakiyudin. This version is an independent rebuild.
