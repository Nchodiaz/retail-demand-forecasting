# Retail Demand Forecasting

An end-to-end data analysis case study that predicts monthly product demand for each shop-item pair using the Kaggle **Predict Future Sales** dataset.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data%20wrangling-150458?logo=pandas)
![scikit-learn](https://img.shields.io/badge/scikit--learn-modeling-F7931E?logo=scikitlearn&logoColor=white)

## Business question

Can recent sales history, product category and shop-level behavior provide a useful monthly demand forecast for inventory planning?

## What I built

- cleaned and aggregated daily transactions into monthly demand;
- created historical demand lags at 1, 2, 3, 6 and 12 prior observed shop-item records;
- added lagged product, category, shop and shop-category averages;
- used a temporal holdout instead of a random train/test split;
- compared a linear baseline with a Random Forest model;
- generated model diagnostics and a feature-importance view.

## Recorded exploratory result

| Model | Validation RMSE |
|---|---:|
| Linear regression | 2.4250 |
| Random Forest | **2.0710** |

The recorded Random Forest RMSE was **14.6%** lower than the linear baseline on month 33. This is a historical, exploratory result on observed shop-item combinations, not a validated production forecast. The original Kaggle files are not included; the December 2026 review inspected the code and charts but did not rerun this benchmark.

![Predictions versus actual values](assets/predictions-vs-actual.png)

![Random Forest feature importance](assets/feature-importance.png)

## Reproduce the analysis

1. Download the competition files from [Kaggle - Predict Future Sales](https://www.kaggle.com/c/competitive-data-science-predict-future-sales/data).
2. Place `sales_train.csv` and `items.csv` in the repository root.
3. Create a virtual environment and install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Run:

   ```bash
   python analysis.py
   ```

The raw competition data is intentionally excluded from Git because of its size and licensing. Generated charts and the analysis script are included.

## Reproducibility checks

A synthetic end-to-end smoke test exercises sparse transactions, missing prices, feature generation, temporal splitting, model fitting, chart output and report parameter consistency. It passed on Python 3.12 with pandas 2.2.3 and 3.1.2 (scikit-learn 1.8.0). Run without the Kaggle files:

```bash
python -m unittest discover -s tests -v
```

This test verifies execution, not the historical benchmark; that comparison remains exploratory until rerun with a calendar-aligned eligible scoring grid.

## Analytical limitations

- The lag implementation shifts observed shop-item rows; when months are missing, a one-record lag is not necessarily a one-calendar-month lag. A calendar-aligned grid or keyed month joins are needed before interpreting the lag labels as calendar periods.
- The target and predictions were clipped to 0–20 units, so the recorded RMSE describes that restricted target, not unconstrained demand.

- The evaluation covers shop-item combinations observed in the source transactions; a production inventory forecast should construct the complete scoring grid.
- Product and shop IDs are treated as numeric inputs. A stronger version would use suitable encodings or native categorical models.
- One temporal holdout is useful for a case study, but rolling backtests would provide a more reliable estimate of generalization.
- Promotions, stock-outs and other exogenous drivers are not present in the dataset.

## Next steps

- construct a complete month/shop/item scoring grid and use calendar-aligned lags;
- add rolling-origin validation and a simple naive last-month baseline;
- compare LightGBM/CatBoost with the baseline models;
- add price momentum and revenue features;
- package feature generation as a tested pipeline.

## Repository structure

```text
.
|-- analysis.py
|-- assets/
|   |-- feature-importance.png
|   `-- predictions-vs-actual.png
|-- requirements.txt
`-- README.md
```

## Author

**Ignacio Díaz Guidet** — Data Analyst · Python · SQL · forecasting

[LinkedIn](https://www.linkedin.com/in/nachodiazg/) · [Portfolio](https://github.com/Nchodiaz)
