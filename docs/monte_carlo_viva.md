# Integrated market comparison viva

Open **Instrument comparison**. Enter two tickers you choose, or upload two daily CSVs, then click **Run both methods**. A Yahoo Finance symbol may require an exchange suffix. Leave both choices blank until you decide what to show.

## What to say to the professor

“My project compares the same two selected instruments using two methods. In the ML view, I ask whether the next session closes up. I train Logistic Regression, Random Forest and XGBoost using each instrument's own chronological history. I show the test dates and compare accuracy to always-up and previous direction, then use balanced accuracy and the confusion matrix to check how well the model handles down days.

“In the Monte Carlo view, I ask what range of future prices is plausible under a model calibrated to historical log returns. I align the two series by shared exchange-local dates, estimate the mean and covariance of the returns and sample thousands of correlated scenarios. The shaded band is the interval from the 5th to the 95th simulated price percentile at each step. The ending-return chart compares the instruments on a percentage scale regardless of currency or index units.

“I use GBM for a direct one-session comparison as well. Each test date gets an up probability from the analytic GBM formula fitted on 63 trailing returns. I apply the same 0.5 threshold on exactly the same dates as the ML models. The longer simulation answers a second question about uncertainty, which I evaluate using historical interval coverage.”

## Live demonstration

1. Enter your two symbols and run the comparison. Point out the source, coverage and held-out dates for each instrument.
2. Open **ML direction models**. Identify each instrument's best model by accuracy, then compare it to its always-up and GBM next-up baselines. Select the instrument and model whose confusion matrix you want to discuss.
3. Open **Monte Carlo simulation**. Show the median and band for both instruments. Use the return distribution and the VaR and expected shortfall columns to compare downside. Change the horizon from 30 to 60 shared sessions and describe what moves.
4. Check nominal 90% historical interval coverage. Each rolling check uses only information through its own origin. Origins overlap and their outcomes can be dependent.
5. Open **Research benchmark** for the fixed SPY/NIFTY Bank experiments, Qin comparison and pipeline test cases.

## Likely questions

**What is Monte Carlo, and what is GBM?** Monte Carlo repeatedly samples outcomes. Geometric Brownian motion is the assumed price process. In this implementation log returns are Gaussian and price levels remain positive because returns are compounded exponentially. Correlated shocks represent historical co-movement. [MIT OpenCourseWare, Stochastic Calculus](https://ocw.mit.edu/courses/18-642-topics-in-mathematics-with-applications-in-finance-fall-2024/mit18_642_f24_lec19_1.pdf)

**Why do the market dates differ?** Each ML model uses its own exchange calendar and predicts the next session on that calendar. Monte Carlo pairs dates shown by both exchanges. A shared date can still have different close times, and a shared step can span a holiday in one market. Correlation measures association in these aligned historical observations.

**How do I interpret the downside metrics?** The 95% VaR is the 95th percentile of simulated ending losses. Expected shortfall is the mean loss in that simulated tail. Both depend on the selected lookback, horizon and GBM assumptions.

**Which method is more accurate?** For next-session direction, compare GBM next-up and the three classifiers by accuracy, balanced accuracy or ROC-AUC on identical test dates within each instrument. The analytic GBM probability removes Monte Carlo sampling noise from the one-session test. For a multi-session simulation interval, compare historical coverage to its nominal 90% level and examine the width.

**What are the limitations?** GBM assumes constant return parameters during the horizon and no explicit jumps. The inputs are cached historical prices in native units, and the comparison does not convert them into a common investor currency. A model's performance can change over time. Neither view measures executable trading returns.

