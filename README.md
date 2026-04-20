# StockAI - Next-Day Stock Forecast (Free Data + Free Models)

Predicts the **next trading session close** using only historical data up to the latest completed session.

Built with:
- **Backend:** FastAPI (Python)
- **Frontend:** React + Vite (TypeScript)
- **Data:** Yahoo Finance via `yfinance` (free)
- **Models:** ARIMA + Exponential Smoothing + HistGradientBoosting + Linear anchor (all free/open-source)

---

## What this app does

1. Forecasts next close price for a ticker.
2. Labels next-day bias as:
   - `bullish` (predicted close > latest close)
   - `bearish` (predicted close < latest close)
   - `neutral`
3. Shows confidence evidence:
   - confidence score (%)
   - directional hit rate
   - MAE / RMSE / MAPE
   - interval hit rate
   - model agreement spread
4. Shows last 30-session prediction vs actual chart.
5. Shows sector watchlist with quick bullish/bearish color cards.

---

## Requirements

- Python 3.9+
- Node.js 18+ and npm

---

## Setup

From project root:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Frontend dependencies:

```bash
cd frontend
npm install
cd ..
```

---

## Run (recommended)

```bash
./run.sh
```

Then open:

- `http://127.0.0.1:5173`

`run.sh` starts both backend and frontend and auto-selects a free backend port if 8000 is busy.

---

## Manual run

Backend:

```bash
cd backend
../venv/bin/uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Frontend:

```bash
cd frontend
BACKEND_PORT=8000 npm run dev
```

---

## API endpoints

### Health

`GET /api/health`

### Full next-day forecast

`GET /api/next-day-forecast/{symbol}?max_sessions=0`

- `max_sessions=0` uses as much history as allowed (capped internally).
- Set a value (e.g. `252`) to constrain training length.

### Quick bias (sidebar)

`GET /api/quick-bias/{symbol}?max_sessions=252`

Lightweight endpoint used by watchlist cards.

---

## How to use the UI

1. Enter a ticker (or click one from the left watchlist).
2. Click **Forecast Next Day**.
3. Read key cards:
   - `Prediction (Next Close)`
   - `Predicted Move`
   - `Bias`
   - `Confidence (estimated)`
4. Review:
   - **Why this prediction?**
   - **Model Components**
   - **Past 30 Sessions chart**
5. In the sidebar:
   - click **Refresh** to update watchlist quick forecasts
   - card color:
     - greenish = bullish quick bias
     - reddish = bearish quick bias

---

## Understanding confidence and metrics

- **Confidence (estimated):** composite score from historical directional performance, error quality, model agreement, and interval calibration.
- **Directional Hit Rate:** how often predicted bias matched actual bias in recent walk-forward validation.
- **MAE / RMSE / MAPE:** forecast error metrics (lower is better).
- **Model Agreement (std):** spread between model components (lower = more agreement).
- **95% Interval + Interval Hit Rate:** uncertainty band and its historical calibration.

---

## Notes / limits

- Yahoo Finance free data may be delayed by exchange rules.
- This is a research/learning tool, not financial advice.
- Market prediction is inherently noisy; treat outputs probabilistically.

---

## Project structure

```text
stockAI/
  backend/
    main.py
    requirements.txt
  frontend/
    src/
      App.tsx
      api.ts
      main.tsx
      styles.css
    package.json
    vite.config.ts
  run.sh
  requirements.txt
  RUN.txt
```

---

## UI screenshot

![StockAI UI](./docs/ui-screenshot.png)
