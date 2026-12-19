# EcoPulse India — AI-Powered Individual Carbon Footprint Tracker

A longitudinal daily/weekly carbon footprint tracker with **Scikit-Learn time-series forecasting**, **rolling anomaly spike detection**, and a **grounded Generative AI Eco-Coach** (`gemini-2.5-flash` + deterministic offline fallback), calibrated for India.

## Key Features
- **India-Calibrated Emission Factors (`factors.py`)**: Uses India's CEA grid emission factor (`0.71 kg CO₂e/kWh`), Indian transit modes (Metro, Auto Rickshaw CNG, Two-Wheeler, Cars, Domestic Flights), Indian diet baselines, and a `150 kg CO₂e/month` sustainable target.
- **SQLite Persistence & Demo Seeder (`database.py`)**: Auto-creates `carbon_tracker.db` and seeds 30 days of realistic time-series logs including 2 abnormal emission spikes on first run.
- **Longitudinal ML Engine (`ml_engine.py`)**:
  - `forecast_month_end()`: Fits `LinearRegression` on daily cumulative emissions to project month-end totals with $R^2$ and MAE metrics.
  - `detect_emission_spikes()`: Flags spike days exceeding the causal 7-day rolling $\mu + 1.5\sigma$ threshold and pinpoints the root-cause activity.
- **Grounded Gen AI Eco-Coach (`ai_coach.py`)**: Sends only a compact JSON telemetry summary (never raw DB rows) to `gemini-2.5-flash` (cached with `@st.cache_data`) with a deterministic rule-based offline fallback, an interactive **What-If Scenario Simulator**, and grounded Q&A.
- **Interactive Dashboard (`app.py`)**: Streamlit + Plotly multi-tab dashboard (`ML Analytics`, `Gen AI Eco-Coach`, and `Capstone Architecture & Math`).

## Quick Start (Local)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# Optional: set GEMINI_API_KEY in .env or enter it in the sidebar
python -m streamlit run app.py
```

For Streamlit Community Cloud, open **Manage app → Settings → Secrets** and add:

```toml
GEMINI_API_KEY="replace_with_your_new_api_key"
```

Do not commit a real API key. The app uses the local `.env` file during local development and the Streamlit secret in deployment.
