# Data access and local execution

The notebook expects the NPA Historical Trend of Petroleum Products Prices workbook in `data/` with the filename:

`Historical-Trend-of-Petroleum-Products-Prices_1989-to-1st-August-20261.xlsx`

The workbook was used for the 11 December 2026 full run but is not included in the public release archive because redistribution rights have not yet been confirmed. Obtain the workbook from the National Petroleum Authority or use the copy already lawfully held by the authors, then place it in `data/`.

The EIA daily ULSD series is a separate input required only for the proxy formula benchmark. Download the daily series from the U.S. Energy Information Administration and save it as a CSV with `DATE` and `DDFUELUSGULF` columns (or as the corresponding EIA XLS and export the two columns to CSV). The full daily file is required to compute all training and holdout pricing-window averages. The March–April 2026 window means in Supplementary Table S4 are not a substitute for the complete daily file.

Run the main notebook on Windows with `run_full_notebook_windows.bat`. The first complete end-to-end execution was completed in an isolated Linux environment on 11 December 2026; local Windows execution remains an author-side confirmation step.
