# AMR Forecasting (iNTS)

Forecast next-month site-level resistance prevalence for iNTS antibiotics.

## Quickstart
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install pandas numpy scikit-learn matplotlib
python3 forecast_v1.py --outdir ts_outputs_v2
python3 forecast_v2.py --outdir ts_outputs_v2
