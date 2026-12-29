# Retail Demand Forecasting

How much sales history should a retailer use to decide which shop–item pairs to forecast next month?

**Six months of recent activity gave the lowest Random Forest error in each of six monthly backtests.** Across all previously observed pairs, the model reduced pooled RMSE by **22.8%** versus repeating last month’s sales. The six-month rule covered **75.4% of observed units** after clipping.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data%20wrangling-150458?logo=pandas)
![scikit-learn](https://img.shields.io/badge/scikit--learn-modeling-F7931E?logo=scikitlearn&logoColor=white)

## Choosing the activity window

A longer window adds many pairs with zero sales. To compare the five rules fairly, I scored them on the same **2,424,981 shop–item–month observations** from May through October 2015. Each rule predicts zero for previously seen pairs outside its window. The naive method forecasts the previous calendar month's sales and scores **0.64954 RMSE** on this common set. Lower is better.

| Recent activity | Rows forecast by the model | Unit coverage | Linear regression RMSE | Random Forest RMSE |
|---|---:|---:|---:|---:|
| 1 month | 193,695 | 52.7% | 0.58123 | 0.51115 |
| 3 months | 409,920 | 68.7% | 0.58290 | 0.50226 |
| **6 months** | **664,576** | **75.4%** | **0.58951** | **0.50148** |
| 12 months | 1,084,328 | 79.3% | 0.60574 | 0.50220 |
| All prior months | 2,424,981 | 81.0% | 0.60755 | 0.50203 |

The six-month model used 72.6% fewer forecasts than the full-history model. Its RMSE advantage over that model was only **0.11%**. The comparison supports a practical default for this dataset. The same six months were used to select and assess the window, so a later period would be needed to evaluate that choice independently.

On the **664,576 rows selected by the six-month rule alone**, Random Forest scored 0.9278 versus 1.2177 for the naive forecast, a 23.8% reduction. This narrower comparison excludes returning pairs that the rule missed.

[Monthly scores and coverage](benchmarks/rolling-origin.tsv) · [Experiment design, data provenance and historical benchmark](benchmarks/README.md)

## How the backtest works

1. Remove duplicate transactions and sum net units by calendar month, shop and item.
2. Before each month, select pairs with at least one transaction in the preceding six months. Apply the same rule to every training month. An eligible pair without a transaction in the target month gets zero sales.
3. Build lags at exactly 1, 2, 3, 6 and 12 calendar months. If January had five units and February had no transaction for the pair, March's first two lags are zero and five. Add previous-month averages by item, category, shop and shop–category.
4. Refit linear regression and Random Forest from January 2014 through the month before each forecast. Training expands at every step. The activity window controls eligibility, while older transactions remain available for training and lags.
5. Clip forecasts and monthly targets to 0–20 units. Pool squared errors across rows before taking the square root.

## Cold start and inventory limits

**19.0% of observed units came from shop–item pairs with no prior transaction together.** They count towards total units in the coverage calculation. Without an advance assortment list they cannot be identified as scoring rows at forecast time. A new combination may involve a product already sold elsewhere.

The case study measures recorded sales. Stock-outs, promotions and planned launches are unavailable. For inventory decisions, the next step would be to use each shop’s planned assortment and test a separate forecast for first-time pairs.

## Reproduce

Use Python 3.11+ in a virtual environment. Put `sales_train.csv` and `items.csv` from [Predict Future Sales](https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales/data) beside `analysis.py`, or supply their directory with `--data-dir`. Raw files and local outputs are ignored by Git.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python analysis.py
```

The default run writes monthly scores, pooled metrics, a Spanish-language report and final-month plots to `resultados/`. Tests use synthetic fixtures and check the recorded monthly aggregates. They require no competition files.

To train all five alternatives with scikit-learn, run the following command. This fits 30 forests, with up to 7.2 million training rows per fit.

```bash
python analysis.py --sensitivity --output-dir resultados/comparison
```

Each window has a separate folder. The combined table is `resultados/comparison/sensitivity.csv`. The [benchmark notes](benchmarks/README.md) describe the accelerated implementation used for the recorded comparison and the independent checks against scikit-learn.

## Author

**Ignacio Díaz Guidet** — Data Analyst · Python · SQL · forecasting

[LinkedIn](https://www.linkedin.com/in/nachodiazg/) · [Portfolio](https://github.com/Nchodiaz)
