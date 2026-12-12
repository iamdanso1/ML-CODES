# Forecasting Petroleum Product Prices in Ghana

Thesis codebase: a like-for-like comparison of **SARIMA**, **Random Forest**,
**XGBoost** and **LSTM** on National Petroleum Authority price data, benchmarked
against a random walk.

---

## Quick start

```bash
pip install -r requirements.txt
jupyter lab notebooks/Ghana_Petroleum_Price_Forecasting.ipynb
```

Run the notebook top to bottom. It writes every figure to `outputs/figures/`
(300 dpi PNG plus a vector PDF) and every table to `outputs/tables/`
(CSV plus a LaTeX version of the headline table).

To run the whole study on a different product, change one line in the
configuration cell:

```python
PRIMARY_TARGET = "PMS_price"      # or AGO_price, LPG_price, RFO_price, ATK_ghs, ...
```

---

## Layout

```
data/                     NPA workbooks, BoG file, LI 2186, CPI bulletin  (inputs)
data/processed/           tidy panel written by the ETL                   (generated)
notebooks/
  Ghana_Petroleum_Price_Forecasting.ipynb    the deliverable
  thesis_pipeline_part{1,2,3}.py             its source, in py:percent format
src/
  npa_etl.py              parses the NPA workbook into a tidy panel
  forecasting.py          features, metrics, the four models, the evaluation protocol
  thesis_viz.py           figure theme and chart helpers
  build_notebook.py       assembles (and optionally executes) the notebook
outputs/figures/          22 thesis-ready figures                         (generated)
outputs/tables/           metrics, diagnostics, forecasts                 (generated)
```

Editing the `.py` parts and rebuilding keeps the notebook reviewable in git:

```bash
python src/build_notebook.py --execute
```

---

## What the data actually supports

The thesis proposal lists four sources. Only one is present in `data/`:

| Source | Variable | Status |
|---|---|---|
| NPA | Product prices and their ex-refinery / tax / margin components, 1989-2026 | **available** |
| Bank of Ghana | Monthly USD/GHS rate | **available** — carried on every row of the NPA workbook |
| Bank of Ghana | `Interbank FX Rates Historical.xlsx` | unusable: 2 days of data, not a series |
| Ghana Statistical Service | Monthly CPI / inflation | **missing** — only one PDF bulletin (June 2012) |
| NPA | Monthly consumption volumes (PMS / AGO / LPG) | **missing** — no volume file |
| NPA | LI 2186 pricing formula | available as a reference document |

So the dependent variable is a **price**, not a consumed volume, and inflation
cannot enter as a regressor. Section 1.1 of the notebook states this in the
output itself. If the CPI series and the volume series are obtained later they
join the panel on the month index and nothing else needs changing.

### The panel

`src/npa_etl.py` turns the NPA workbook — a human-formatted spreadsheet with
merged product headers and a different layout per sheet — into a tidy panel:

| Series | Months | Span |
|---|---|---|
| Residual Fuel Oil | 224 | Sep 2007 – Aug 2026 |
| Premix | 212 | Jan 2009 – Aug 2026 |
| Aviation kerosene, marine gas oil, gas oil (mines/rig) | 188 | Jan 2011 – Aug 2026 |
| Petrol (PMS), Diesel (AGO), LPG, Kerosene — ex-pump | 90 | Sep 2007 – Jun 2015 |

The ex-pump series for the four consumer products stop in June 2015, when
deregulation ended NPA publication of them; only the regulated products
continue to 2026. The three internationally-quoted series are also expressed in
GHS per litre using the NPA's own reference rate. Each pricing-window quote is
converted using the FX rate recorded for that same window before the converted
quotes are averaged by month; multiplying monthly mean prices by monthly mean
FX rates can give a different result.

---

## Method

**Target.** Trees and the LSTM are given the **log return**, not the price
level: a tree cannot predict outside the range of its training targets, so
handing it a series that has tripled since training guarantees failure for
reasons unrelated to the model. Levels are rebuilt from the last observed
price. SARIMA reaches the same place through differencing.

**Information set.** Every feature is dated `t-1` or earlier, so all four models
condition on exactly what a genuine one-step-ahead forecast would know.

**Protocol.**

- chronological split, final 24 months held out and never used for model selection
- headline: one step ahead, parameters selected on the training span and frozen; lagged inputs update monthly through the hold-out
- secondary: recursive rolling-origin forecasts at horizons 1–12, with model coefficients re-fitted at each origin; the selected hyperparameters and SARIMA order remain fixed from the training sample
- rolling origins begin in September 2024 and end in September 2025 (13 origins), after the August 2024 model-selection cutoff; each horizon therefore contains 13 forecasts
- benchmarks: random walk and seasonal naive
- metrics: RMSE, MAE, MAPE, sMAPE, MASE, R², Theil's U2, bias, directional accuracy
- significance: Diebold-Mariano with the Harvey-Leybourne-Newbold correction
- replication: the whole benchmark re-run on every product series

**Why Theil's U2 and MASE carry the argument.** R² against a trending price
level is easy to inflate and says little. Theil’s U² compares against the random walk directly — below 1 means the model beat it. MASE is separately scaled by the in-sample one-step naïve MAE.

---

## Corrected audit outputs (December 2026)

The archive contains an earlier executed notebook dated 24 October 2026 and a rebuilt source notebook. During the December 2026 audit, the model-evaluation code was corrected in three important places: conventional one-step MASE scaling, directional accuracy using the preceding observed month, and rolling-origin dates that begin after the August 2024 model-selection cutoff.

The headline one-step forecasts were independently re-fitted using the selected training-only hyperparameters and saved in `outputs/tables/corrected_holdout_predictions.csv`. Corrected metrics and pairwise DM comparisons are in `corrected_holdout_metrics.csv` and `corrected_dm_pairwise.csv`. The rolling-origin experiment was independently re-run for 13 origins (September 2024–September 2025), 12 horizons and 13 forecasts per horizon; its results are in `corrected_multi_horizon_predictions.csv` and `corrected_multi_horizon_profile.csv`. The corrected planning envelope, feature dictionary and permuted-target diagnostic are also saved in `outputs/tables/`. The reproducible target-permutation script is `permuted_target_diagnostic.py`.

The complete rebuilt notebook was executed from the first cell through the final summary cell on 11 December 2026. The full run completed the 128-specification SARIMA AICc search, 40-configuration Random Forest search, 60-configuration XGBoost search, five-seed LSTM fit, duplicated-channel RF ablation, 13-origin by 12-horizon rolling-origin evaluation, 12-series transferability exercise and 12-month conditional forecast. Total wall-clock runtime was 489.4 seconds (8 min 9 sec) in the pinned audit environment. The executed notebook is retained as `notebooks/Ghana_Petroleum_Price_Forecasting_executed_v4.ipynb`; the machine-readable log is `outputs/tables/round4_full_run_log.json`. The earlier 24 October notebook is retained only for historical comparison.

The corrected headline results remain modest: Random Forest has the lowest full-holdout RMSE (1.514 GHS/L versus 1.574 for the random walk), but the random walk has lower MAE (1.015 versus 1.104 GHS/L) and MAPE (8.87% versus 9.56%). The DM tests do not establish robust superiority after adjustment for multiple comparisons. The target is the export-quoted Gas Oil (Mines/Rig) price converted to GHS/L, not domestic retail diesel and not petroleum demand.

## Reproducibility

`RANDOM_STATE = 42` seeds every random process. The LSTM additionally fits five
seeds and averages their predictions, so the reported result does not depend on
one initialisation; the notebook plots the spread between seeds so the reader
can see how much that mattered.

Hyper-parameters are tuned by randomised search over a `TimeSeriesSplit`, where
each validation fold is strictly later than the data used to fit it.

---

## Environment

The successful 11 December 2026 run used Python **3.13.5**, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, statsmodels 0.14.6, XGBoost 3.1.3, PyTorch 2.10.0+cpu, Matplotlib 3.10.8 and openpyxl 3.1.5 on Linux x86_64 (AMD EPYC 9V74, 3 vCPU, CPU-only). Exact versions are pinned in `requirements-audit-lock.txt`. The run completed in 489.4 seconds. This execution was performed in an isolated Linux environment, not on Prince’s personal Windows computer; `run_full_notebook_windows.bat` is included for the author’s local confirmation before submission.


## Supplementary validation scripts

The package includes two supplementary scripts used for additional checks reported in the revised thesis:

- `python sensitivity_checks.py` — interpolation sensitivity, feature ablation, MASE scaling, and paired Random Forest-versus-naive checks.
- `python classical_benchmarks.py` — additional random-walk-with-drift, ETS, and ARIMAX benchmark comparisons.

Both scripts use paths relative to this project folder. Results are saved under `outputs/tables/`. Run the main notebook first if you want to regenerate the primary figures and tables. These supplementary checks are separate from the main notebook workflow.

## Round 4 proxy-benchmark work

`build_eia_proxy_benchmark.py` computes the exact daily EIA Gulf Coast ULSD means for the two NPA pricing windows, converts each mean from USD/gal to USD/L, applies the NPA window exchange rate, fits a constant margin on training windows only, and evaluates the 24-month holdout against the random walk. It requires the full EIA daily CSV/XLS input. The four March–April 2026 window averages reported in Supplementary Table S4 were verified by the supervisor; the full holdout proxy has not yet been computed because the complete daily file was not present in the working files.

The original NPA workbook is not included in the public release archive pending confirmation of redistribution rights. Place the workbook in `data/` before executing the notebook; see `DATA_ACCESS.md`. GitHub push, licence selection (with co-author approval), release tag and Zenodo DOI are not yet complete.
