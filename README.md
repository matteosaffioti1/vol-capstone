# Can machine learning rescue volatility management?

**Evidence from nine equity markets, 2008 to 2026**

Capstone project for *AI for Finance*, Master in Finance, IE Business School.
Author: Matteo Saffioti.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/matteosaffioti1/vol-capstone/blob/main/vol_capstone_main.ipynb)

## The question

Volatility targeting means scaling equity exposure down when expected risk is high and up when it is low. Whether it improves risk-adjusted returns is debated: Moreira and Muir (2017) find that it does, while Cederburg, O'Doherty, Wang and Yan (2020) find no systematic outperformance out of sample. Both studies use simple volatility estimates. This project asks whether a better forecast, built with machine learning, makes volatility targeting pay off after transaction costs.

## What the notebook does

* **Data:** daily open, high, low and close prices for nine equity indices (S&P 500, Euro Stoxx 50, DAX, FTSE 100, Nikkei 225, IBEX 35, FTSE MIB, Bovespa, IPC Mexico) and the VIX, from January 2000 (April 2007 for the Euro Stoxx 50) to 30 November 2026.
* **Target:** the average squared daily close-to-close return over the next 5 and 22 trading days.
* **Forecasters:** EWMA (RiskMetrics), HAR, HAR-X (HAR plus the VIX, the high-low range and recent negative returns), LightGBM pooled across markets, and a hybrid in which LightGBM corrects HAR-X. The hybrid was added after the first results and is reported as a check.
* **Validation:** walk-forward from 2008 with yearly refits, a gap of h days between training and test data, yearly hyperparameter tuning on the last two training years only, and automatic look-ahead checks.
* **Evaluation:** QLIKE loss with Diebold-Mariano tests; a volatility-targeting backtest (weekly rebalancing, leverage cap of 2, 5 basis points of cost per unit of turnover) with Sharpe ratios, drawdowns, turnover, break-even costs, certainty-equivalent gains and a block bootstrap; robustness checks across sub-periods, market conditions, no leverage, a placebo test and random seeds; HAR-X coefficients, SHAP values and an error analysis.

## Main findings

Figures from the submitted run. All numbers are reproduced by the notebook.

1. **Better information improves volatility forecasts.** At the 5-day horizon, HAR-X has 12.0% lower QLIKE loss than HAR (Diebold-Mariano t = −6.40), significant in all nine markets and positive in every sub-period (Tables 3 and 9).
2. **Machine learning adds nothing on top of it.** LightGBM and the hybrid are both significantly worse than HAR-X at 5 days (t = 2.59 and 2.21) and at 22 days (t = 3.39 and 2.45). At 22 days, no model beats HAR (Table 3).
3. **Better forecasts do not make better portfolios.** No forecaster's volatility-targeted portfolio beats buy-and-hold on the Sharpe ratio (0.37 to 0.40 against 0.45), and the differences between forecasters are small and not significant (Tables 5 and 8).
4. **Volatility management controls risk.** Without leverage, it matches buy-and-hold's Sharpe ratio with about 13% volatility instead of 17% and a maximum drawdown of about −36% to −38% instead of −49% (Table 11).

## How to run it

**Option 1: Google Colab (nothing to install).** Click the badge above, then Runtime > Run all. The first code cell copies this repository, including the data snapshot, into the Colab session. A full run takes about 25 to 30 minutes on free Colab.

**Option 2: your own computer.**

```
git clone https://github.com/matteosaffioti1/vol-capstone.git
cd vol-capstone
pip install -r requirements.txt
jupyter notebook vol_capstone_main.ipynb
```

Then run all cells. The notebook can also be opened in VS Code with the Jupyter extension.

## Repository structure

```
vol_capstone_main.ipynb   The full analysis, from raw data to every table and figure
data/raw/                 The data snapshot used for all results (nine indices and the VIX) and download_info.json
outputs/                  Tables (CSV), figures (PNG) and environment.txt, created when the notebook runs
requirements.txt          Packages needed to run the notebook
```

## Data and reproducibility

* **Sources:** Yahoo Finance (through the `yfinance` package) for index prices, and FRED (series VIXCLS) for the VIX.
* **Snapshot:** the files in `data/raw` were downloaded once (the date is in `download_info.json`) and are included so that every result can be reproduced exactly. The notebook only downloads data if these files are missing. The Yahoo Finance data is included solely to allow replication of this academic project. Deleting `data/raw` makes the notebook download a fresh copy, but results may then differ slightly because data providers revise history.
* **Fixed settings:** the sample end date (30 November 2026), all random seeds, and LightGBM's deterministic mode.
* **Exact package versions** used in the submitted run are written to `outputs/environment.txt`.
* **Built-in checks:** the notebook stops if any VIX value from the same day or later would be used, or if any training target overlaps the year being forecast. A placebo test with shuffled targets confirms there is no leakage.

## Use of generative AI

Claude (Anthropic), an AI assistant, was used to help scope the research question, design the validation and backtest, write and debug the Python code in this notebook, and interpret the results. The author made the final design decisions, ran all analyses, verified the results and can explain every step.
