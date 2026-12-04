# Qin benchmark

Mingyu Qin (2026), “Empirical Research on Daily Direction Prediction of S&P 500 ETF Based on Machine Learning and Multivariate Technical Indicators,” AITIA 2026 proceedings, vol. 16, pp. 412–420. [Paper PDF](https://journals.zeuspress.org/index.php/conference/article/download/1343/1306) · [DOI](https://doi.org/10.70267/aitia.2026412420)

| Setting | Paper | Project choice |
|---|---|---|
| Data (§3.1, pp. 413–414) | Yahoo Finance SPY daily OHLC, adjusted close and volume, from 2010 through part of 2026. Exact collection date and adjustment configuration unspecified. | See each run configuration for provider, adjustment, and exact dates. |
| Target (§3.2, p. 414) | Next session’s adjusted close strictly exceeds today’s adjusted close. Otherwise 0. | Same rule, with both session dates recorded. |
| Features (§3.2, p. 414) | 21 features spanning daily and intraday returns, trading range, volume change, moving-average ratios, rolling volatility, momentum, RSI, MACD and returns on QQQ, IWM, TLT, GLD, USO, UUP and VIX. Exact indicator windows, formulas and cross-asset cutoff handling unspecified. | Explicit trailing formulas in features.py. Both arms omit volume. The augmented arm adds strictly prior-date cross-asset returns. |
| Split and validation (§3.3, pp. 414–415) | First 80% train, last 20% test. Time-series cross-validation. Fold count, boundary gap, tuning grid, scaling, seeds and threshold unspecified. | Four expanding folds, a strict label-date boundary, fold-local scaling for LR, training CV accuracy for selection, and a fixed 0.5 threshold. |
| Models and comparisons (Table 1, p. 416, baseline discussion p. 417) | LR, RF, XGBoost and SVM. Majority class corresponds to predicting up. | LR, RF, XGBoost, always-up and previous-direction. NIFTY Bank is an independent evaluation. |

## Table 1 (p. 416)

| Model | Test accuracy | CV accuracy | Up precision | Up recall | Up F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | .5360 | .5075 | .6108 | .5086 | .5550 | .5393 |
| SVM | .5189 | .5057 | .5857 | .5279 | .5553 | .5076 |
| Random Forest | .5177 | .5024 | .5757 | .5794 | .5775 | .5253 |
| Logistic Regression | .5177 | .4914 | .5760 | .5773 | .5766 | .5112 |
| Majority class | .5690 | — | — | — | — | — |

XGBoost trails the paper’s majority baseline by 3.30 percentage points. Our SPY experiment is a partial reproduction. The provider snapshot, dates, feature formulas and explicit validation settings can differ. Accuracy differences across studies are descriptive. See the dashboard and results report for the exact run differences.

