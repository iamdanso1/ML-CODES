@echo off
setlocal
cd /d "%~dp0"
if not exist "data\Historical-Trend-of-Petroleum-Products-Prices_1989-to-1st-August-20261.xlsx" (
  echo ERROR: Place the NPA Historical Trend workbook in the data folder first.
  echo See DATA_ACCESS.md for the expected filename and source.
  pause
  exit /b 1
)
python -m pip install -r requirements-audit-lock.txt
python -m jupyter nbconvert --to notebook --execute "notebooks\Ghana_Petroleum_Price_Forecasting.ipynb" --output "Ghana_Petroleum_Price_Forecasting_executed_local.ipynb" --ExecutePreprocessor.timeout=7200 --ExecutePreprocessor.kernel_name=python3
if errorlevel 1 (
  echo NOTEBOOK EXECUTION FAILED. Check the cell error in the output notebook.
  pause
  exit /b 1
)
echo Notebook completed. Compare outputs\tables\headline_metrics.csv with the Round 4 run log.
pause
