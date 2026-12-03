# Nasrin Sajeer — Uncertainty-Aware Electricity Demand Forecasting Prototype

This archive contains a completed prototype research project for an MBZUAI application portfolio.

## Research question

Can a lag-based Ridge regression model improve electricity-demand forecasting over a 24-hour seasonal-naive baseline while providing useful nominal 90% prediction intervals?

## What is included

- `run_experiment.py`: reproducible Python experiment
- `requirements.txt`: required Python packages
- `results/metrics.csv`: measured results from the completed run
- `results/forecast_intervals.png`: original forecast figure
- `results/forecast_intervals_pdf.png`: resized PDF-friendly figure
- `paper.md`: formal research paper in Markdown
- `paper.pdf`: formatted PDF paper

## Run the prototype

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_experiment.py --smoke
python run_experiment.py
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_experiment.py --smoke
python run_experiment.py
```

The first run downloads the real UCI ElectricityLoadDiagrams20112014 dataset. Outputs are written to `results/`.

## Reported completed results

The paper reports the completed temporal-test run dated 21 July 2026:

- Ridge MAE: 8.487
- Seasonal-naive MAE: 11.878
- Ridge RMSE: 12.818
- Seasonal-naive RMSE: 20.914
- Nominal 90% interval coverage: 92.91%
- Mean interval width: 48.493

This is a prototype/pilot study, not a production system or a claim of a universally superior forecasting method. The paper reports only the work completed so far: three-client aggregation, Ridge regression, seasonal-naive comparison, chronological evaluation, split-conformal interval calibration, metrics, and the forecast figure.

## Dataset

UCI ElectricityLoadDiagrams20112014: https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014

Do not redistribute the raw dataset unless permitted by its license. The code downloads it when the experiment is run.
