# Oil production forecasting on the Volve field

Comparing Arps decline curve analysis, XGBoost and an LSTM for daily oil
forecasting on Equinor's Volve field (2008-2016), with a leave-one-well-out
test, SHAP explanations and a hybrid DCA x XGBoost model.

## Key results (chronological test set: last 20% of each well's history)

| Model | Inputs | MAE (Sm3/d) | RMSE (Sm3/d) | R2 | WAPE (%) |
|---|---|---|---|---|---|
| Arps DCA | time only | 217.7 | 261.6 | -0.56 | 67.6 |
| XGBoost (sensors) | operating data | 442.5 | 536.1 | -5.53 | 137.4 |
| Hybrid DCA x XGBoost (sensors) | time + operating data | 190.5 | 246.8 | -0.38 | 59.1 |
| XGBoost (sensors + history) | + yesterday's production | 92.2 | 113.9 | 0.71 | 28.6 |
| LSTM (sensors + history), 3 seeds | 14-day sequences | 82.7 (72.1-89.2) | 111.1 (99.3-119.1) | 0.72 (0.68-0.78) | 25.7 (22.4-27.7) |

The first three models never see test-period oil volumes, so they make true
multi-month forecasts. The last two get yesterday's metered volume every day,
which makes them one-day-ahead forecasts, an easier task.

![Hybrid DCA x XGBoost forecast on well F-14](figures/hybrid_F14.png)

The full write-up is in [report.pdf](report.pdf).

- **Trees cannot extrapolate.** Training covers the high-rate years and the test
  period is the low-rate tail. The sensors-only XGBoost stays flat at the lowest
  levels it saw in training (about 650-850 Sm3/d on F-14 while the well made
  100-300), so it does worse than DCA. Dropping `DAYS_ON` made this worse
  (WAPE 153.5%), so well age is not the cause.
- **Hybrid model.** Letting DCA carry the trend and XGBoost predict the ratio
  of actual production to the DCA forecast reduced WAPE from 67.6% to 59.1%
  compared with DCA alone, about 13% lower in relative terms. It beat DCA on
  5 of 6 wells. Its pooled R2 is still negative (-0.38), so over the test
  period it does worse than predicting the test-period mean: it improves the
  decline curve but is not yet a good long-range forecast.
- **Most of the one-day-ahead accuracy comes from persistence**, not from the
  sensors. Adding history cuts XGBoost WAPE from 137% to 29%.
- **The same floor probably hits XGBoost with history on F-14** (WAPE 78.4%
  against 10.6% for the LSTM). Yesterday's volumes there fall below anything
  in training, and its predictions level off above the actual rate.
- **Blind-well test.** A sensors-only model trained on the other wells gave
  usable estimates for the two long-lived wells, F-14 (WAPE 36%, R2 0.70) and
  F-12 (43%, R2 0.61). F-11 reached 43% WAPE, but its R2 was negative. The
  model failed on F-1 C, F-15 D and F-5 (WAPE 124-409%), whose operating ranges
  differ from the others. In short, it generalised to 2 of 6 wells.
- **SHAP.** Wellhead pressure, `DAYS_ON` and wellhead temperature dominate. Choke
  opening pushes predictions up as it increases, which is physically sensible.
  Downhole pressure ranks last, likely because its gauge is missing on about
  26% of days.

## Per-well test WAPE (%)

| Well | DCA | XGB sensors | Hybrid | XGB + history | LSTM |
|---|---|---|---|---|---|
| 15/9-F-1 C | 32.9 | 206.2 | 20.3 | 20.6 | 21.7 |
| 15/9-F-11 | 49.1 | 163.4 | 39.0 | 27.9 | 13.9 |
| 15/9-F-12 | 69.5 | 42.4 | 74.2 | 11.2 | 41.1 |
| 15/9-F-14 | 112.0 | 316.0 | 72.8 | 78.4 | 10.6 |
| 15/9-F-15 D | 18.0 | 173.0 | 15.4 | 11.1 | 10.3 |
| 15/9-F-5 | 10.2 | 49.6 | 9.4 | 20.9 | 3.1 |

The LSTM column here, and the LSTM row in `results/temporal_test_results.csv`,
come from the single seed-42 run in Cell 10 (pooled WAPE 25.6%). The key
results table above reports the mean of the three seeds in
`results/lstm_three_runs.csv` (Cell 14), so the two differ slightly.

## Notes on the data

- 7,998 producing days after cleaning. F-12 (2,836) and F-14 (2,723) dominate.
- F-5 is labelled as an oil producer for 121 days in 2016, so it is included,
  even though it was a water injector for most of the field's life.
- Fitted Arps b values sit on the bounds: about 2 for F-1 C, F-11, F-15 D and
  F-5, which suggests pressure support from injection, and about 0
  (exponential) for F-12 and F-14.

## Method

Chronological 80/20 split per well, with the last 15% of training used for
early stopping. Every ratio and history feature is lagged at least one day.
Imputation and scaling use statistics from the training rows only.

## Reproduce

1. Download `Volve production data.xlsx` from Equinor and put it in `data/` (see [data/README.md](data/README.md)).
2. `pip install -r requirements.txt`
3. Run `volve_production_ml.ipynb`. It is generated from `volve_pipeline.py`
   by `python make_notebook.py volve_pipeline.py volve_production_ml.ipynb`.

## Data

Equinor Volve dataset, used under the Equinor Open Data Licence. The data file is not stored in this repository.

