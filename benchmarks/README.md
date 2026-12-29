# Backtest notes

## Data

The study uses daily transactions from January 2013 through October 2015. The [competition](https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales/data) archive required authentication. The two CSVs extracted from the public Kaggle copies by [atmadja](https://www.kaggle.com/datasets/atmadja/predict-future-sales) and [ameliadhea](https://www.kaggle.com/datasets/ameliadhea/competitive-data-science-predict-future-sales) matched byte for byte. The digests below identify those files. They have not been compared against an official competition checksum.

| Input | Rows | SHA-256 |
|---|---:|---|
| sales_train.csv | 2,935,849 | `aa23f232a697beffc7764e06a3ede7007eba8c222ad7babbf61bd98841a65972` |
| items.csv | 22,170 | `4e606be321bd5f0e0d6dc35fe4c3eb15ded96eef6305cc6d7aa3187ee3b6a85d` |

Removing six exact duplicates and aggregating gives 1,609,124 observed shop–item–month rows. Sixty shops and 21,807 distinct products had transactions. The backtest assumes complete previous months and a stable product category. Prices are excluded from the predictors.

## Reading the [monthly results](rolling-origin.tsv)

- **window** counts prior months in which a transaction can qualify a pair. Returns count as transactions. The value `all` includes every pair previously observed at that point in time. Block 0 is January 2013. Validation blocks 28–33 are May–October 2015.
- **n_train** counts training rows from block 12 through the preceding block. **n** counts eligible rows at the forecast date. **n_common** counts all pairs known before the same date, regardless of eligibility.
- **units** and **total** sum clipped sales for eligible and all observed pairs respectively. Unit coverage is the ratio of these sums across months. **zeros** counts eligible zero targets after clipping. **new_rows** counts pairs observed for the first time that month.
- **naive**, **lr** and **rf** denote the calendar-month baseline, linear regression and Random Forest. Columns ending in `_rmse` use the eligible rows unless they contain `_common_`. The latter include previously known pairs outside the window, each assigned a zero forecast. Their squared errors sum to **excluded_sse**.
- A window's common RMSE is `sqrt(sum(n × rmse² + excluded_sse) / sum(n_common))`. The corresponding eligible RMSE is `sqrt(sum(n × rmse²) / sum(n))`. Calculate both ratios before taking square roots. The naive method has identical common scores across windows because it already forecasts zero whenever the prior month is missing.

## Sensitivity to the window

| Window | Eligible rows with zero target | Eligible naive RMSE | Eligible RF RMSE | RF error reduction |
|---|---:|---:|---:|---:|
| 1 month | 58.7% | 2.0722 | 1.5110 | 27.1% |
| 3 months | 70.2% | 1.5201 | 1.1433 | 24.8% |
| 6 months | 78.5% | 1.2177 | 0.9278 | 23.8% |
| 12 months | 85.8% | 0.9659 | 0.7440 | 23.0% |
| All prior months | 93.4% | 0.6495 | 0.5020 | 22.7% |

These scores describe different subsets. Use the [common-set results](../README.md#choosing-the-activity-window) for model selection. The six-month window remained first when any one scoring month was removed, without refitting. This is a sensitivity check on six consecutive months. It does not establish statistical significance.

There were 32,499 first-time pairs across validation months. They represented 68,504 of 359,979 clipped units. Forecasting for these pairs requires a separate cold-start policy and an assortment available before the month begins. Repeating the backtest with a wider window cannot address this gap.

## Reproducibility

The reference run used Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and scikit-learn 1.8.0. The repository uses standard scikit-learn estimators. Each forest has 100 bootstrap trees, maximum depth 5, half the predictors considered per split and seed 42. Each fit starts from scratch. IDs are numeric. Lag features preserve historical counts before clipping.

The recorded five-window sweep accelerated tree fitting by aggregating bootstrap weights and target sums at each distinct float32 feature value. It used the same training rows, random draws and hyperparameters. Standard scikit-learn fits reproduced all six three-month forest RMSEs and the one-month October predictions. A full scikit-learn refit for the six-month window in October reproduced both the eligible RMSE (0.98254) and the common RMSE (0.50729). Replaying the saved forests against the calendar-aligned features reproduced the recorded RMSEs for all 30 window–month combinations. These checks do not constitute a second full training run for every combination. The accelerated implementation and trained models are outside this repository. Use `python analysis.py --sensitivity` to fit all 30 forests independently with scikit-learn.

## Historical holdout

The [earlier implementation](https://github.com/Nchodiaz/retail-demand-forecasting/tree/e8ebb876b404f7460b3d8d670638e92711786428) selected pairs observed in the validation month. It also shifted rows, so 12,656 of 31,531 October rows used data older than September for the first lag. Its recorded values were reproduced to four decimals.

| October 2015 model | Earlier implementation | Change only the five lags |
|---|---:|---:|
| Linear regression | 2.4250 | 2.4066 |
| Random Forest | 2.0710 | 2.0939 |

Correct calendar alignment slightly increased RF error on those same rows. The new evaluation also changes eligibility and the months scored. The difference between the earlier holdout and the common-set figures cannot be attributed to lag correction.

<details>
<summary>Archived plots from the earlier holdout</summary>

![Historical predictions versus actual values](../assets/predictions-vs-actual.png)

![Historical Random Forest feature importance](../assets/feature-importance.png)

</details>
