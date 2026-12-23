# EcoPulse India — AI-Powered Carbon Footprint Tracker

A longitudinal daily/weekly carbon footprint tracker with **Scikit-Learn time-series forecasting**, **rolling anomaly spike detection**, and a **grounded Generative AI Eco-Coach** (`gemini-flash-latest` + deterministic offline fallback), calibrated for India.

## Key Features
- **India-Calibrated Emission Factors (`factors.py`)**: Uses India's CEA grid emission factor (`0.71 kg CO₂e/kWh`), Indian transit modes (Metro, Auto Rickshaw CNG, Two-Wheeler, Cars, Domestic Flights), Indian diet baselines, and a `150 kg CO₂e/month` sustainable target.
- **Session-Isolated SQLite & Demo Seeder (`database.py`)**: Auto-creates `carbon_tracker.db`, assigns logs to a browser session, and seeds that session with 30 days of demo logs including 2 intentional spikes.
- **Longitudinal ML Engine (`ml_engine.py`)**:
  - `forecast_month_end()`: Fits `LinearRegression` on daily cumulative emissions to project month-end totals with $R^2$ and MAE metrics.
  - `detect_emission_spikes()`: Flags spike days exceeding the causal 7-day rolling $\mu + 1.5\sigma$ threshold and pinpoints the root-cause activity.
- **Grounded Gen AI Eco-Coach (`ai_coach.py`)**: Sends only a compact JSON telemetry summary (never raw DB rows) to `gemini-flash-latest` (cached with `@st.cache_data`) with a deterministic rule-based offline fallback, an interactive **What-If Scenario Simulator**, and grounded Q&A. The UI reports Live API only after a successful Gemini response; failures show a diagnostic reason without exposing the key.
- **Interactive Dashboard (`app.py`)**: Streamlit + Plotly dashboard with `ML Analytics` and `Gen AI Eco-Coach` tabs, plus date-range-filtered CSV and JSON log downloads.

## Quick Start (Local)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# Optional: set GEMINI_API_KEY in .env
python -m streamlit run app.py
```

For Streamlit Community Cloud, open **Manage app → Settings → Secrets** and add:

```toml
GEMINI_API_KEY="replace_with_your_new_api_key"
```

Do not commit a real API key. The app reads keys in this order: Streamlit Secrets, `GEMINI_API_KEY`/`GOOGLE_API_KEY` environment variables (including local `.env`), then an optional key supplied by an embedding/integration. The API-key field is intentionally not exposed in the app interface.

Logs and demo resets are scoped to a browser session. Streamlit Community Cloud's local filesystem is not a durable database service; for durable multi-user history across app restarts, configure a managed database before relying on it for production data.

## Architecture & Math

### India calibration and activity-level accounting

EcoPulse estimates daily emissions using activity quantities and India-calibrated emission factors:

$$
E_{\text{day}}(t) = \sum_{i \in \text{Activities}(t)} Q_i \times EF_i
\quad (\text{kg CO}_2\text{e})
$$

The electricity grid factor is **0.71 kg CO₂e/kWh**, based on the Central Electricity Authority (CEA) India weighted grid average. Transport, food, and shopping factors are project estimates informed by published methodology; see the in-app methodology table for references and applicability. The app uses a **150 kg CO₂e/month** personal benchmark (about 1.8 t/year).

### Month-end forecast

`ml_engine.forecast_month_end()` aggregates logs into a continuous daily series, forms month-to-date cumulative emissions, fits ordinary least squares `LinearRegression` against elapsed calendar days, and extrapolates to the final day of the month:

$$
C(d) = \sum_{t=1}^{d} E_{\text{day}}(t), \qquad
\hat{C}(d) = \beta_1 d + \beta_0, \qquad
\hat{E}_{\text{month}} = \hat{C}(D_{\text{month}})
$$

The dashboard reports the fitted slope ($\beta_1$), intercept, $R^2$, and mean absolute error (MAE) against the observed cumulative series. If there are fewer than two month-to-date days, it falls back to the recent 30-day average. These are descriptive fit metrics; they are not a holdout-set validation score.

### Causal rolling anomaly detection

For each day $t$, the detector computes the mean $\mu_t$ and population standard deviation $\sigma_t$ of the preceding seven days. The window is shifted by one day, so the day being tested cannot inflate its own baseline. The threshold has a 0.35 kg standard-deviation floor, and a spike must also exceed the 5 kg sustainable daily benchmark:

$$
\text{Threshold}_t = \mu_t + 1.5\,\max(\sigma_t, 0.35)
$$

$$
\text{Spike}(t) =
\mathbb{I}\left(
E_{\text{day}}(t) > \text{Threshold}_t
\;\land\;
E_{\text{day}}(t) > 5.0
\right)
$$

When a spike is detected, the app attributes it to the highest-emitting logged activity on that day.

### Model and product comparison

| Dimension | Static carbon calculator | EcoPulse |
|---|---|---|
| Data granularity | One-time annual survey estimates | Daily/weekly SQLite activity logs with dates |
| Regional calibration | Often generic regional averages | India CEA grid factor, Indian transport and diet factors |
| Predictive capability | Retrospective snapshot | Month-end linear trajectory with $R^2$ and MAE |
| Anomaly attribution | Usually hidden in averages | Causal rolling 7-day threshold and top-activity attribution |
| Recommendations | Generic tips | Gemini Flash recommendations with deterministic offline fallback |
| Scenario planning | Re-enter a full questionnaire | Interactive What-If sliders against the 150 kg/month benchmark |

### India emission-factor reference

The factors below are in kg CO₂e per listed unit. They are estimates for tracking and comparison, not audited measurements.

| Category | Activity | Factor | Unit | Lower-carbon alternative |
|---|---|---:|---|---|
| Electricity | Grid Electricity (CEA India Avg) | 0.71 | kWh | Shift AC to 26°C / BLDC fan or rooftop solar |
| Electricity | Home Air Conditioner (1.5T) | 1.14 | hour | Set thermostat to 26°C + ceiling fan |
| Electricity | Diesel Generator Backup | 2.15 | hour | Inverter + lithium battery backup |
| Electricity | LPG Cooking Gas | 2.98 | kg | Induction cooktop powered by solar/efficient grid |
| Transport | Petrol Car / Cab | 0.192 | km | Metro / suburban rail or shared/EV cab |
| Transport | Diesel Car / SUV | 0.225 | km | Metro / EV cab or carpool |
| Transport | Petrol Two-Wheeler | 0.058 | km | Electric scooter or bicycle for short trips |
| Transport | Auto Rickshaw (CNG) | 0.068 | km | Shared e-rickshaw or Metro feeder bus |
| Transport | City Bus (AC/Non-AC) | 0.042 | km | Metro rail or e-bus |
| Transport | Metro / Local Train | 0.029 | km | Walking or cycling for short hops |
| Transport | Domestic Flight (Economy) | 0.155 | km | Train for suitable routes |
| Transport | Electric Scooter / EV Cab | 0.024 | km | Bicycle or walking for short errands |
| Food | Vegetarian Thali / Meal | 0.85 | meal | Local millet/lentil-based plant meal |
| Food | Vegan Plant-Based Meal | 0.52 | meal | Already a low-carbon choice |
| Food | Eggetarian Meal | 1.18 | meal | Dal/chana plant protein |
| Food | Chicken / Fish Meal | 1.95 | meal | Plant-based dal or veg thali |
| Food | Mutton / Red Meat Meal | 6.40 | meal | Chicken or plant protein |
| Food | Milk / Dairy Beverage | 0.36 | cup | Black tea/coffee or oat/soy milk |
| Food | Restaurant Food Delivery | 1.35 | order | Home-cooked meals or dine-in pickup |
| Shopping | Fast Fashion Apparel | 12.50 | item | Thrift, swap, or extend wear |
| Shopping | Online E-Commerce Parcel | 1.80 | parcel | Consolidate orders or buy locally |
| Shopping | Electronics / Gadget Accessory | 18.00 | item | Repair or buy refurbished |
| Shopping | Groceries & Household Essentials | 2.40 | basket | Refillable/bulk local staples |
| Shopping | Secondhand / Repaired Item | 1.10 | item | Already a circular-economy choice |

### Gen AI telemetry and privacy

The coach receives a compact JSON summary of aggregated recent totals, category budgets, top activities, forecast metrics, and detected anomalies. It does **not** receive raw SQLite rows. With no API key or if Gemini is unavailable, the deterministic offline coach is used. Do not put an API key in source control; configure it through local `.env` or Streamlit Community Cloud Secrets.
