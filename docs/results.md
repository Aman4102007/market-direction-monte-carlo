# Research results

On SPY, all three classifiers beat previous direction by accuracy in both feature arms, and always-up beat every classifier. On NIFTY Bank, Random Forest led with 51.66% accuracy. Its margin over always-up was 0.12 percentage points, equivalent to one additional correct classification in 815 sessions.

## Holdout coverage

| Experiment | Raw session range | Training samples (up / down-flat) | Holdout feature dates | Holdout target dates | Test samples (up / down-flat) |
|---|---|---|---|---|---|
| SPY, both arms | 2010-01-04 to 2026-10-30 | 3,345 (1,832 / 1,513) | 2023-06-30 to 2026-10-29 | 2023-07-03 to 2026-10-30 | 837 (469 / 368), 56.03% up |
| NIFTY Bank | 2010-01-04 to 2026-10-30 | 3,258 (1,727 / 1,531) | 2023-07-04 to 2026-10-29 | 2023-07-05 to 2026-10-30 | 815 (420 / 395), 51.53% up |

The holdouts use the next **trading** session, so the first SPY prediction uses Friday's close and resolves Monday. The paper used SPY; NIFTY Bank models here were fitted and validated solely on NIFTY Bank.

### SPY · Price only

| Model | Accuracy % | Balanced accuracy % | Up F1 % | Down/flat recall % | ROC-AUC | TN / FP / FN / TP | Δ always up (pp) | Δ previous (pp) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Always up | 56.03 | 50.00 | 71.82 | 0.00 | — | 0 / 368 / 0 / 469 | 0.00 | +4.18 |
| Previous direction | 51.85 | 51.13 | 57.08 | 45.11 | — | 166 / 202 / 201 / 268 | -4.18 | 0.00 |
| Logistic Regression | 55.56 | 49.66 | 71.30 | 0.82 | 0.4788 | 3 / 365 / 7 / 462 | -0.48 | +3.70 |
| Random Forest | 55.32 | 49.95 | 70.32 | 5.43 | 0.4700 | 20 / 348 / 26 / 443 | -0.72 | +3.46 |
| XGBoost | 55.32 | 50.12 | 70.03 | 7.07 | 0.5198 | 26 / 342 / 32 / 437 | -0.72 | +3.46 |

### SPY · Price + cross-asset

| Model | Accuracy % | Balanced accuracy % | Up F1 % | Down/flat recall % | ROC-AUC | TN / FP / FN / TP | Δ always up (pp) | Δ previous (pp) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Always up | 56.03 | 50.00 | 71.82 | 0.00 | — | 0 / 368 / 0 / 469 | 0.00 | +4.18 |
| Previous direction | 51.85 | 51.13 | 57.08 | 45.11 | — | 166 / 202 / 201 / 268 | -4.18 | 0.00 |
| Logistic Regression | 55.32 | 49.68 | 70.74 | 2.99 | 0.4925 | 11 / 357 / 17 / 452 | -0.72 | +3.46 |
| Random Forest | 55.44 | 49.96 | 70.56 | 4.62 | 0.4654 | 17 / 351 / 22 / 447 | -0.60 | +3.58 |
| XGBoost | 54.12 | 49.26 | 68.63 | 8.97 | 0.4868 | 33 / 335 / 49 / 420 | -1.91 | +2.27 |

### NIFTY Bank · Price only

| Model | Accuracy % | Balanced accuracy % | Up F1 % | Down/flat recall % | ROC-AUC | TN / FP / FN / TP | Δ always up (pp) | Δ previous (pp) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Always up | 51.53 | 50.00 | 68.02 | 0.00 | — | 0 / 395 / 0 / 420 | 0.00 | +1.10 |
| Previous direction | 50.43 | 50.38 | 51.90 | 48.86 | — | 193 / 202 / 202 / 218 | -1.10 | 0.00 |
| Logistic Regression | 50.80 | 49.44 | 66.27 | 5.06 | 0.5212 | 20 / 375 / 26 / 394 | -0.74 | +0.37 |
| Random Forest | 51.66 | 50.47 | 65.56 | 11.65 | 0.5181 | 46 / 349 / 45 / 375 | +0.12 | +1.23 |
| XGBoost | 50.18 | 49.35 | 61.33 | 22.03 | 0.4812 | 87 / 308 / 98 / 322 | -1.35 | -0.25 |

ROC-AUC uses the model's probability scores. The two fixed baselines contribute hard labels. TN and TP count correct calls for down/flat and up, respectively. Each confusion matrix uses actual labels as rows and predicted labels as columns, ordered 0 then 1. Fold-level accuracy and exact validation boundaries are in the [SPY validation CSV](../results/spy/validation.csv), [NIFTY Bank validation CSV](../results/nifty_bank/validation.csv), and the respective `run_config.json` files.

## SPY partial reproduction of Qin

| Model | Qin accuracy % | Our price-only % | Difference (pp) | Our augmented % | Difference (pp) |
|---|---:|---:|---:|---:|---:|
| XGBoost | 53.60 | 55.32 | +1.72 | 54.12 | +0.52 |
| SVM | 51.89 | — | — | — | — |
| Random Forest | 51.77 | 55.32 | +3.55 | 55.44 | +3.67 |
| Logistic Regression | 51.77 | 55.56 | +3.79 | 55.32 | +3.55 |
| Majority class / always up | 56.90 | 56.03 | -0.87 | 56.03 | -0.87 |

| Setting | Qin | This experiment |
|---|---|---|
| Data | Yahoo Finance, 2010 through an unspecified date in 2026 | Cached Yahoo chart API, 2010-01-04 to 2026-10-30, vendor Adj Close and raw delivered OHLC |
| Holdout | Last 20%, exact dates unspecified | 2023-07-03 to 2026-10-30 by target date, 837 rows, strict label cutoff at the training boundary |
| Inputs | 21 technical and cross-asset features, including volume | 13 price indicators or 20 total with seven prior-date cross-asset returns, volume omitted |
| Validation and decision rule | Chronological split and time-series CV, fold details and threshold unspecified | Four expanding folds, fold-local LR scaling, tuning by accuracy, fixed 0.5 threshold |

The differences are descriptive across distinct evaluations. Qin's XGBoost trails his majority baseline by 3.30 pp. Our augmented XGBoost trails our always-up baseline by 1.91 pp. The absolute score rose relative to the paper while the test period, up frequency and features differ. [Qin, Table 1, p. 416](https://journals.zeuspress.org/index.php/conference/article/download/1343/1306)

## Controlled SPY ablation

With identical eligible rows, folds, labels, threshold and search grids, adding seven lagged cross-asset returns changed accuracy by −0.24 pp for LR, +0.12 pp for RF and −1.19 pp for XGBoost. The same hyperparameters were selected in both arms for each model. The RF gain is one correct call. XGBoost's ROC-AUC fell from 0.5198 to 0.4868. The cached cross-asset series use New York or Chicago exchange-local session dates. The join uses only bars dated strictly before SPY's feature date and within seven calendar days, including when VIX has its own schedule. There was no improvement shared by the three classifiers.

## Actual SPY errors

| Feature date | Target date | Adjusted close then → next | Return | LR probability up | Predicted / actual |
|---|---|---|---:|---:|---|
| 2025-04-02 | 2025-04-03 | 555.31 → 527.94 | −4.93% | 0.5356 | Up / down |
| 2025-04-11 | 2025-04-14 | 525.23 → 530.32 | +0.97% | 0.4912 | Down / up |

These are price-only predictions. On April 3, all three classifiers and both baselines called up. The return was much larger than the direction label alone conveys. The inputs cover past prices, so omitted news and sudden market moves are plausible reasons these models missed such a session. The experiment did not test an event-level explanation. On April 14, all three classifiers called down and both baselines called up correctly. LR's score was 0.0088 below the fixed threshold, so it was a borderline call for that model. Changing the threshold after viewing either example would contaminate the holdout.

## Interpretation and limits

SPY's price-only LR called just 10 sessions down/flat and got 3 of 368 actual down/flat sessions right. Its 55.56% accuracy coexists with 49.66% balanced accuracy and a 0.4788 ROC-AUC. Previous direction had the highest SPY balanced accuracy across both arms (51.13%). NIFTY Bank RF got one more decision right than always-up and recalled 46 of 395 down/flat sessions. These holdouts establish the measured performance for this data and protocol. Weak input signal, overfitting and changing market relationships are plausible explanations. The experiment does not separate those causes or estimate statistical significance from one holdout per market.

The Yahoo snapshot is historical and lacks a point-in-time revision archive. NIFTY Bank uses Yahoo's delivered Adj Close, which differs slightly from its Close field. Thirteen dated null bars are recorded in the source sidecar; adjacent evaluation samples that would use a return across one of these gaps are excluded. Rolling indicators count available bars. The VIX input drops null-price calendar placeholders and uses the latest eligible prior-date return. Direction accuracy weights small and large moves equally and does not measure executable returns, costs or profitability.

