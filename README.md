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
Run the notebook; the last cell prints the test-set table as Markdown and saves `results_test.csv` and `results_cv.csv`. Paste the table here.

## Run
1. `pip install -r requirements.txt`
2. Put `train.csv` next to the notebook (or configure Kaggle credentials via environment variables, never in the notebook).
3. Run all cells (about a minute).

## Credit
Started as a team project for the Fuzzy Logic course (ITS Surabaya, 2022) by Vira Varicha Rahmatya, Azaria Dhea Rismaya, Za'imatul 'Arifah and Ahmad Hisbu Zakiyudin. This version is an independent rebuild.
