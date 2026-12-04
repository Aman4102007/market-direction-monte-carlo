# Viva guide

## Two-minute presentation

“My project asks whether we can predict the next trading session's direction using information already available after today's close. The label is one only when the next adjusted close is higher. I tested Logistic Regression, Random Forest and XGBoost against always-up and previous-direction rules.

“SPY is the primary benchmark because Qin studied it. The final SPY holdout has 837 sessions from July 2023 to October 2026. I used chronological ordering, four expanding validation folds inside the training period and a strict cutoff on when training labels become known. Logistic Regression's scaler fits within each fold. Both SPY feature arms used the same test dates.

“On SPY, the best price-only classifier was Logistic Regression at 55.56%, while always-up scored 56.03%. Its down/flat recall was only 0.82%. Our price-only XGBoost had the highest SPY ROC-AUC at 0.5198. Lagged cross-asset features raised Random Forest accuracy by 0.12 percentage points and lowered accuracy for the other two models. Qin's best test accuracy was 53.60%, below his 56.90% majority baseline. The dates and feature construction differ, so this is a partial reproduction.

“I also trained and evaluated NIFTY Bank separately. Random Forest scored 51.66%, one correct call ahead of always-up on 815 sessions. Across both markets, the difference between accuracy and the confusion matrices matters. Even when a model calls most up days correctly, it can miss most down days. These measurements describe classification performance. Profitability would need a separate backtest with realistic execution, sizes and costs.”

## Dashboard walkthrough

1. Open **SPY → Price only → Model comparison**. Point out the 56.03% always-up line in the table, the LR accuracy and balanced accuracy, and the validation/test date distinction.
2. Open **Confusion & ROC** with Logistic Regression selected. Show TN = 3, FP = 365, FN = 7, TP = 462. Point to the ROC diagonal and XGBoost's 0.5198 AUC.
3. Open **Test-date errors** and filter April 2025. Describe the two examples below.
4. Show **Qin benchmark** and **Feature ablation**. Read the evaluation differences beside the scores and highlight the shared dates across ablation arms.
5. Switch the top market control to **NIFTY Bank**. Show the one-correct-call margin and the 11.65% down/flat recall for RF. The validation and downloads tab shows the audit artifacts.

## Two real errors

- **SPY, April 3, 2025.** At the previous close LR assigned 0.5356 to up and predicted 1. The adjusted close fell from 555.31 to 527.94 (−4.93%), so the actual class was 0. The other price-only classifiers and both baselines also failed. A large surprise is one plausible explanation. The experiment used no event or news inputs and makes no causal attribution.
- **SPY, April 14, 2025.** At the April 11 close LR assigned 0.4912 to up and predicted 0. The next close rose from 525.23 to 530.32 (+0.97%), so the actual class was 1. Both baselines were correct. The LR score was close to the fixed cutoff. This example illustrates sensitivity near the decision threshold.

## Tough questions

**Why these models?** LR provides a regularized linear benchmark with scaling so features with different ranges can enter on comparable terms. RF averages randomized trees to capture nonlinearities and interactions. XGBoost adds trees sequentially to reduce classification loss, providing a second nonlinear approach with explicit depth and learning-rate controls.

**Why always-up?** Its accuracy equals the share of up sessions. SPY had 469 ups in 837 test sessions, so a score over 50% alone tells little. Always-up attains 56.03% accuracy with zero down/flat recall. Previous direction asks whether carrying forward today's observed sign is sufficient.

**Where did models improve or fall short?** SPY's three models in both arms beat previous direction (51.85%) by raw accuracy and fell below always-up. NIFTY Bank RF beat previous direction by 1.23 pp and always-up by 0.12 pp. One extra correct call offers weak evidence of a repeatable edge.

**How was look-ahead controlled?** Inputs use trailing calculations. The feature date precedes the target date. Training labels must resolve strictly before the first prediction session of the next block. Scaling and hyperparameter tuning occur within training folds. Cross-asset bars come from earlier exchange-local dates. A test perturbs future prices to verify earlier input rows are unchanged. The cached historical vendor snapshot can still contain past revisions.

**How do we handle weekends, holidays and gaps?** The next session is the next usable listed bar. The SPY Friday-to-Monday pair demonstrates calendar alignment. Known null NIFTY Bank bars are recorded, and the pipeline excludes adjacent samples whose labels or previous-direction returns would bridge a flagged gap.

**Is this a fair comparison with the paper?** Model-to-baseline comparisons within each market use identical target dates. The paper comparison is descriptive because Qin's exact cutoffs, indicator formulas, tuning and fold details are unspecified and our SPY features omit volume and lag cross-asset data. Qin's 56.90% baseline and our 56.03% baseline also reflect different up-day shares.

**Why show balanced accuracy and ROC-AUC?** Balanced accuracy averages the two class recalls. ROC-AUC examines whether the model ranks up sessions higher across thresholds. LR's SPY accuracy of 55.56% and balanced accuracy of 49.66% reveal how heavily the predictions favor the up class.

**Does this establish overfitting or changing market conditions?** The reports show weak discrimination and small or negative baseline margins. The study did not isolate their causes. Overfitting, weak inputs and changes in relationships over time are plausible.

**Why doesn't up/down accuracy establish profitability?** The label treats a 0.01% move and a 5% move equally. A trading result depends on move sizes, when orders can execute, exposure, fees and slippage. A model that uses today's final close may only be executable after that price is observed. A trading backtest must reflect that timing.

**Does NIFTY Bank show transfer learning?** Each market has its own fitted models, folds, and holdout. This tests the same protocol on two markets.

