# Next-Day Market Direction Prediction

*A Research Benchmark and Cross-Market Evaluation*

This B.Tech CSE project evaluates three classifiers and two fixed baselines on separate SPY and NIFTY Bank holdouts. At the close of session t, the target is 1 if the next session's adjusted close is higher than today's adjusted close. Each prediction retains both dates.

- [Research results](docs/results.md)
- [Qin paper benchmark](docs/paper_benchmark.md)
- [Viva guide](docs/viva_guide.md)
- [Monte Carlo stock comparison and viva walkthrough](docs/monte_carlo_viva.md)

## Launch locally in Windows

From a VS Code PowerShell terminal at the workspace root, run:

```powershell
.\launch_dashboard.cmd
```

Open http://127.0.0.1:8501. The VS Code equivalent is **Terminal → Run Task → Market benchmark: Launch dashboard**. The server binds to the loopback interface and disables Streamlit usage statistics. Press Ctrl+C in the terminal to stop it.

The default **Instrument comparison** view starts with two blank ticker fields. Enter two Yahoo Finance symbols, or attach local daily CSVs, then select **Run both methods**. The comparison keeps the selected pair together across **ML direction models** and **Monte Carlo simulation**. Select **Research benchmark** for the original fixed experiments and test report.

The direction table includes **GBM next-up** alongside the ML models and simple baselines. The GBM probability uses an analytic one-session calculation from 63 trailing log returns and shares the models' test dates and 0.5 threshold. The separate Monte Carlo charts use the horizon and calibration settings selected in that view.

For an uncached Yahoo symbol, the local application needs network access. The run uses the displayed Yahoo cutoff date and caches the downloaded snapshot under `data/custom/`. For local files, supply exchange-local `Date` and `Adj Close` columns. A local `Close` is accepted only if you select the matching checkbox and the value is suitable for the analysis. The interactive ML run uses each instrument's own trading dates. Monte Carlo uses common dates and offers shorter calibration windows when there are fewer than 252 shared observations.

## Rebuild the saved outputs

Use CPython 3.14. The first command assumes the python.org default per-user install path. Replace it with the full path to your Python interpreter if needed.

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python314\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_experiments.ps1
.\.venv\Scripts\python.exe -m pytest -q --junitxml=results/test_report.xml
```

The runner reads cached Yahoo Finance chart responses in `data/`, normalizes them to CSV, completes SPY first, and then evaluates NIFTY Bank with its own training data. Each market exports `metrics.csv`, `predictions.csv`, `validation.csv` and `run_config.json` under `results/`. The configuration includes hashes of the normalized inputs, date boundaries, feature lists, package versions, hyperparameters and seeds. Training and scoring use one compute thread for deterministic reruns in this environment. Metrics use full scores and the prediction export stores numeric values to 12 significant digits.

The pytest command saves the latest verification results for the dashboard's **Pipeline test cases** tab. The **Test-date errors** tab shows misclassifications from the real holdout.

`download.py` can fetch uncached inputs when Yahoo is reachable. If Yahoo throttles requests, reuse the saved responses or provide local CSVs. A custom download window uses its own raw cache files. Use a different `--directory` to keep its normalized CSVs alongside the default snapshot.

## Use another CSV

Provide one row per session with `Date` and `Adj Close`. Optional `Open`, `High`, `Low` and `Close` enable the intraday and range indicators. Dates should be exchange-local dates in YYYY-MM-DD format. Supply a complete series of valid session bars. Unknown omissions in a local CSV cannot be distinguished from exchange holidays. If the file's `Close` can legitimately serve as the adjusted close, use `--close-is-adjusted`. An optional matching `NAME.source.json` sidecar records provider and adjustment details.

```powershell
.\.venv\Scripts\python.exe experiment.py --ticker SPY --csv data/SPY.csv --output results/custom_spy
```

Add one `--cross SYMBOL=path.csv` argument per cross asset when its prior exchange-date bar is available by the prediction cutoff. The bundled ablation uses U.S. inputs dated strictly before SPY's feature date. The dashboard reads the two bundled market directories.

## Evaluation

Four expanding-window folds choose hyperparameters by validation accuracy. The scaler fits inside each training fold. A training label must resolve strictly before the first feature date of the next validation or test block. The final models use a 0.5 threshold. The previous-direction baseline repeats the sign of the return just observed by the prediction cutoff. Both baselines emit hard labels, so the experiment leaves their probability-based ROC-AUC empty.

The SPY arms share the same eligible dates, training folds and test dates. Each arm selects its hyperparameters on those folds. The experiment freezes both arms before scoring the holdout. Yahoo adjusted bars are a retrieved historical snapshot, with no point-in-time revision archive. Direction forecasting is a classification task. Measuring trading performance would require execution prices, position sizing, costs and a trading backtest.

