"""
Next-day stock close forecast API.

Free data source:
- Yahoo Finance via yfinance (free, often delayed depending on exchange).

Forecasting stack (all free/open-source):
- ARIMA (statsmodels)
- Holt exponential smoothing (statsmodels)
- HistGradientBoostingRegressor (scikit-learn)
- Linear trend anchor
"""

from __future__ import annotations

from datetime import date as date_type
from datetime import datetime, timezone
from urllib.parse import quote_plus
from typing import Any, List, Optional, Tuple

import feedparser
import numpy as np
import pandas as pd
import yfinance as yf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

app = FastAPI(title="StockAI Next-Day Forecast API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ModelComponent(BaseModel):
    model: str
    predicted_close: float
    weight: float


class HistoricalPredictionPoint(BaseModel):
    session_date: str
    predicted_close: float
    actual_open: float
    actual_close: float
    prior_close: float
    predicted_bias: str
    actual_bias: str
    is_direction_win: Optional[bool]
    abs_error: float
    pct_error: float


class NextDayForecastResponse(BaseModel):
    symbol: str
    name: str
    currency: str
    as_of_session_date: str
    as_of_close: float
    next_session_hint: str
    predicted_next_close: float
    predicted_move_abs: float
    predicted_move_pct: float
    price_model_bias: str
    sentiment_adjusted_bias: str
    sentiment_adjusted_move_pct: float
    sentiment_adjusted_next_close: float
    news_sentiment_score: float
    news_sentiment_label: str
    news_headlines_used: int
    news_sources_used: int
    news_sample_headlines: List[str]
    news_items: List["NewsSentimentItem"]
    prediction_interval_low: float
    prediction_interval_high: float
    confidence_score: float
    confidence_level: str
    directional_hit_rate_pct: float
    mae: float
    rmse: float
    mape_pct: float
    model_agreement_std: float
    interval_hit_rate_pct: float
    history_days_used: int
    model_components: List[ModelComponent]
    reasonings: List[str]
    methodology: str
    history_last_30: List[HistoricalPredictionPoint]


class QuickBiasResponse(BaseModel):
    """Quick watchlist payload: headline fields match the full forecast (overall = models + news nudge)."""

    symbol: str
    name: str
    currency: str
    as_of_session_date: str
    as_of_close: float
    predicted_next_close: float
    predicted_move_pct: float
    bias: str
    price_model_predicted_close: float
    price_model_move_pct: float
    price_model_bias: str
    news_sentiment_score: float
    history_days_used: int
    confidence_score: float


_VADER = SentimentIntensityAnalyzer()


class NewsSentimentItem(BaseModel):
    headline: str
    source: str
    sentiment_score: float


def _safe_symbol(raw: str) -> str:
    s = raw.strip().upper()
    if not s or len(s) > 16 or not s.replace(".", "").replace("-", "").isalnum():
        raise HTTPException(status_code=400, detail="Invalid symbol")
    return s


def _bias_from_open(open_px: float, close_px: float) -> str:
    tol = max(abs(float(open_px)) * 1e-9, 1e-6)
    d = float(close_px) - float(open_px)
    if d > tol:
        return "bullish"
    if d < -tol:
        return "bearish"
    return "neutral"


def _regression_stats(x: np.ndarray, y: np.ndarray, slope: float, intercept: float) -> Tuple[float, float, float]:
    fitted = slope * x + intercept
    residuals = y - fitted
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 0.0
    rmse = float(np.sqrt(np.mean(residuals**2)))
    mae = float(np.mean(np.abs(residuals)))
    return r2, rmse, mae


def _try_arima_one_step(series: np.ndarray) -> Optional[Tuple[float, str]]:
    if len(series) < 30:
        return None
    import warnings
    from statsmodels.tsa.arima.model import ARIMA

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order in ((1, 1, 1), (2, 1, 2), (1, 1, 0), (0, 1, 1), (2, 1, 0)):
            try:
                fit = ARIMA(series, order=order).fit(method_kwargs={"warn_convergence": False})
                pred = float(np.asarray(fit.forecast(steps=1)).ravel()[0])
                if np.isfinite(pred) and pred > 0:
                    return pred, f"ARIMA{order}"
            except Exception:
                continue
    return None


def _try_ets_one_step(series: np.ndarray) -> Optional[Tuple[float, str]]:
    if len(series) < 15:
        return None
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        fit = ExponentialSmoothing(
            series,
            trend="add",
            seasonal=None,
            initialization_method="estimated",
        ).fit(optimized=True)
        pred = float(np.asarray(fit.forecast(1)).ravel()[0])
        if np.isfinite(pred) and pred > 0:
            return pred, "ETS(additive trend)"
    except Exception:
        return None
    return None


def _try_hgb_one_step(closes: np.ndarray) -> Optional[Tuple[float, str]]:
    from sklearn.ensemble import HistGradientBoostingRegressor

    c = np.asarray(closes[-min(len(closes), 520) :], dtype=float)
    n = len(c)
    max_lag = 10
    if n < max_lag + 40:
        return None

    x_rows: List[np.ndarray] = []
    y_rows: List[float] = []
    for i in range(max_lag, n - 1):
        window = c[i - max_lag : i + 1]
        wn = window / (window[0] + 1e-12)
        r = np.diff(np.log(window + 1e-12))
        ret1 = (c[i] - c[i - 1]) / (c[i - 1] + 1e-12)
        ret5 = (c[i] - c[i - 5]) / (c[i - 5] + 1e-12) if i >= 5 else 0.0
        ma20 = float(np.mean(c[max(0, i - 19) : i + 1]))
        rel = c[i] / ma20 - 1.0 if ma20 > 0 else 0.0
        feat = np.concatenate([wn, r, np.array([ret1, ret5, rel], dtype=float)])
        x_rows.append(feat)
        y_rows.append(float(c[i + 1]))

    X = np.asarray(x_rows, dtype=float)
    y = np.asarray(y_rows, dtype=float)

    kwargs: dict[str, Any] = {
        "max_depth": 4,
        "max_iter": 100,
        "learning_rate": 0.06,
        "random_state": 42,
        "l2_regularization": 0.08,
        "min_samples_leaf": 8,
    }
    if len(X) >= 100:
        kwargs["early_stopping"] = True
        kwargs["validation_fraction"] = 0.12
        kwargs["n_iter_no_change"] = 15

    model = HistGradientBoostingRegressor(**kwargs)
    model.fit(X, y)

    i = n - 1
    window = c[i - max_lag : i + 1]
    wn = window / (window[0] + 1e-12)
    r = np.diff(np.log(window + 1e-12))
    ret1 = (c[i] - c[i - 1]) / (c[i - 1] + 1e-12)
    ret5 = (c[i] - c[i - 5]) / (c[i - 5] + 1e-12) if i >= 5 else 0.0
    ma20 = float(np.mean(c[max(0, i - 19) : i + 1]))
    rel = c[i] / ma20 - 1.0 if ma20 > 0 else 0.0
    X_pred = np.asarray([np.concatenate([wn, r, np.array([ret1, ret5, rel], dtype=float)])], dtype=float)

    pred = float(model.predict(X_pred)[0])
    if np.isfinite(pred) and pred > 0:
        return pred, "HistGradientBoosting (lag features)"
    return None


def _build_forecast_from_closes(closes: np.ndarray) -> Tuple[float, List[ModelComponent], float, float, float]:
    c = np.asarray(closes, dtype=float)
    n = len(c)
    x = np.arange(n, dtype=float)
    slope, intercept = np.polyfit(x, c, 1)
    lin_pred = float(slope * float(n) + intercept)
    r2, _, _ = _regression_stats(x, c, float(slope), float(intercept))

    parts: List[ModelComponent] = [ModelComponent(model="Linear trend", predicted_close=lin_pred, weight=0.28)]
    ensemble_preds: List[float] = []

    ar = _try_arima_one_step(c[-min(n, 252) :])
    if ar:
        ensemble_preds.append(ar[0])
        parts.append(ModelComponent(model=ar[1], predicted_close=float(ar[0]), weight=0.24))

    et = _try_ets_one_step(c[-min(n, 252) :])
    if et:
        ensemble_preds.append(et[0])
        parts.append(ModelComponent(model=et[1], predicted_close=float(et[0]), weight=0.24))

    hg = _try_hgb_one_step(c)
    if hg:
        ensemble_preds.append(hg[0])
        parts.append(ModelComponent(model=hg[1], predicted_close=float(hg[0]), weight=0.24))

    if not ensemble_preds:
        return lin_pred, [ModelComponent(model="Linear trend (fallback)", predicted_close=lin_pred, weight=1.0)], float(slope), float(intercept), r2

    mean_ensemble = float(np.mean(ensemble_preds))
    pred = 0.72 * mean_ensemble + 0.28 * lin_pred
    return pred, parts, float(slope), float(intercept), r2


def _fetch_daily(symbol: str) -> Tuple[pd.DataFrame, dict[str, Any]]:
    ticker = yf.Ticker(symbol)
    info = ticker.info or {}
    df = ticker.history(period="max", interval="1d", auto_adjust=True)
    if df is None or df.empty:
        raise HTTPException(status_code=404, detail=f"No daily history for {symbol}")
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
    return df.sort_index(), info


def _news_urls(symbol: str, company_name: str) -> List[str]:
    q_sym = quote_plus(f"{symbol} stock")
    q_name = quote_plus(f"{company_name} stock")
    return [
        f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}&region=US&lang=en-US",
        f"https://news.google.com/rss/search?q={q_sym}&hl=en-US&gl=US&ceid=US:en",
        f"https://news.google.com/rss/search?q={q_name}&hl=en-US&gl=US&ceid=US:en",
        "http://feeds.reuters.com/reuters/businessNews",
    ]


def _headline_sentiment(headline: str) -> float:
    return float(_VADER.polarity_scores(headline).get("compound", 0.0))


def _fetch_news_sentiment(
    symbol: str, company_name: str, max_headlines: int = 30
) -> Tuple[float, str, int, int, List[str], List[NewsSentimentItem]]:
    seen: set[str] = set()
    scored: List[Tuple[str, float, str]] = []
    sources: set[str] = set()
    for url in _news_urls(symbol, company_name):
        try:
            feed = feedparser.parse(url)
        except Exception:
            continue
        entries = getattr(feed, "entries", []) or []
        for entry in entries:
            title = str(getattr(entry, "title", "")).strip()
            if not title:
                continue
            norm = title.lower()
            if norm in seen:
                continue
            seen.add(norm)
            src = str(getattr(entry, "source", {}).get("title") or getattr(feed, "feed", {}).get("title") or "unknown").strip()
            score = _headline_sentiment(title)
            scored.append((title, score, src))
            sources.add(src)
            if len(scored) >= max_headlines:
                break
        if len(scored) >= max_headlines:
            break

    if not scored:
        return 0.0, "neutral", 0, 0, [], []

    values = np.array([x[1] for x in scored], dtype=float)
    mean_score = float(np.mean(values))
    # Label thresholds tuned to avoid overreacting to weak language.
    if mean_score > 0.08:
        label = "bullish"
    elif mean_score < -0.08:
        label = "bearish"
    else:
        label = "neutral"
    samples = [x[0] for x in scored[:6]]
    items = [
        NewsSentimentItem(headline=h, source=(src or "unknown"), sentiment_score=round(sc, 4))
        for h, sc, src in scored
    ]
    return round(mean_score, 4), label, len(scored), len([s for s in sources if s]), samples, items


def _walk_forward_validation(df: pd.DataFrame, max_sessions: int, n_days: int = 30) -> Tuple[List[HistoricalPredictionPoint], float, float, float, float, float]:
    if len(df) < 40:
        return [], 0.0, 0.0, 0.0, 0.0, 0.0

    points: List[HistoricalPredictionPoint] = []
    all_idx = list(df.index)
    recent_targets = all_idx[-min(n_days, len(all_idx) - 1) :]

    wins = 0
    graded = 0
    abs_errors: List[float] = []
    pct_errors: List[float] = []
    interval_hits = 0
    interval_total = 0

    for target_ts in recent_targets:
        prior = df[df.index < target_ts]
        if len(prior) < 20:
            continue
        if max_sessions == 0:
            use_n = min(len(prior), 1500)
        else:
            use_n = min(max_sessions, len(prior))
        past = prior.tail(use_n)
        closes = past["Close"].astype(float).values
        pred, _, _, _, _ = _build_forecast_from_closes(closes)

        prior_close = float(past["Close"].iloc[-1])
        row = df.loc[target_ts]
        actual_open = float(row["Open"])
        actual_close = float(row["Close"])

        pred_bias = _bias_from_open(actual_open, pred)
        act_bias = _bias_from_open(actual_open, actual_close)
        if pred_bias == "neutral" or act_bias == "neutral":
            is_win = None
        else:
            is_win = pred_bias == act_bias
            graded += 1
            if is_win:
                wins += 1

        abs_err = abs(actual_close - pred)
        pct_err = abs_err / max(abs(actual_close), 1e-9) * 100.0
        abs_errors.append(abs_err)
        pct_errors.append(pct_err)

        hist_res = np.array([float(x) for x in (past["Close"].values[1:] - closes[:-1])], dtype=float)
        sigma = float(np.std(hist_res)) if len(hist_res) > 2 else float(np.std(closes[-10:])) * 0.6
        lo = pred - 1.96 * sigma
        hi = pred + 1.96 * sigma
        interval_total += 1
        if lo <= actual_close <= hi:
            interval_hits += 1

        points.append(
            HistoricalPredictionPoint(
                session_date=pd.Timestamp(target_ts).date().isoformat(),
                predicted_close=round(pred, 4),
                actual_open=round(actual_open, 4),
                actual_close=round(actual_close, 4),
                prior_close=round(prior_close, 4),
                predicted_bias=pred_bias,
                actual_bias=act_bias,
                is_direction_win=is_win,
                abs_error=round(abs_err, 4),
                pct_error=round(pct_err, 4),
            )
        )

    hit_rate = 100.0 * wins / graded if graded > 0 else 0.0
    mae = float(np.mean(abs_errors)) if abs_errors else 0.0
    rmse = float(np.sqrt(np.mean(np.square(abs_errors)))) if abs_errors else 0.0
    mape = float(np.mean(pct_errors)) if pct_errors else 0.0
    interval_hit = 100.0 * interval_hits / interval_total if interval_total > 0 else 0.0
    return points, hit_rate, mae, rmse, mape, interval_hit


def build_next_day_forecast(symbol: str, max_sessions: int = 0) -> NextDayForecastResponse:
    s = _safe_symbol(symbol)
    if max_sessions != 0 and (max_sessions < 40 or max_sessions > 1500):
        raise HTTPException(status_code=400, detail="max_sessions must be 0 (auto) or between 40 and 1500")

    df, info = _fetch_daily(s)
    if len(df) < 80:
        raise HTTPException(status_code=400, detail="Not enough daily history for a reliable forecast")

    if max_sessions == 0:
        use_n = min(len(df), 1500)
    else:
        use_n = min(max_sessions, len(df))
    train = df.tail(use_n)
    closes = train["Close"].astype(float).values

    pred, components, slope, intercept, r2 = _build_forecast_from_closes(closes)
    as_of_date = pd.Timestamp(train.index[-1]).date()
    as_of_close = float(closes[-1])

    move_abs = pred - as_of_close
    move_pct = move_abs / max(abs(as_of_close), 1e-9) * 100.0
    price_model_bias = "bullish" if move_abs > 0 else "bearish" if move_abs < 0 else "neutral"

    hist_points, hit_rate, mae, rmse, mape, interval_hit_rate = _walk_forward_validation(train, max_sessions=max_sessions, n_days=30)
    agreement_std = float(np.std([c.predicted_close for c in components])) if len(components) > 1 else 0.0

    company_name = str(info.get("shortName") or info.get("longName") or s)
    news_score, news_label, headlines_used, sources_used, sample_headlines, news_items = _fetch_news_sentiment(
        s, company_name
    )
    # Sentiment impact is a bounded nudge on expected move (in % points), not a replacement for price models.
    sentiment_impact_pct = float(np.clip(news_score * 0.65, -0.5, 0.5))
    sentiment_adjusted_move_pct = float(move_pct + sentiment_impact_pct)
    sentiment_adjusted_next_close = as_of_close * (1.0 + sentiment_adjusted_move_pct / 100.0)
    sentiment_adjusted_bias = (
        "bullish" if sentiment_adjusted_move_pct > 0 else "bearish" if sentiment_adjusted_move_pct < 0 else "neutral"
    )

    residual = np.diff(closes)
    sigma = float(np.std(residual)) if len(residual) > 3 else float(np.std(closes[-20:])) * 0.6
    lo = pred - 1.96 * sigma
    hi = pred + 1.96 * sigma

    # Confidence score: weighted blend of direction accuracy, error quality, model agreement, and interval calibration.
    score_hit = min(100.0, max(0.0, hit_rate))
    score_mape = max(0.0, 100.0 - min(100.0, mape * 4.0))
    score_agree = max(0.0, 100.0 - min(100.0, (agreement_std / max(abs(as_of_close), 1e-9)) * 1500.0))
    score_interval = min(100.0, max(0.0, interval_hit_rate))
    confidence = round(0.45 * score_hit + 0.25 * score_mape + 0.20 * score_agree + 0.10 * score_interval, 2)

    if confidence >= 75:
        conf_level = "high"
    elif confidence >= 55:
        conf_level = "medium"
    else:
        conf_level = "low"

    reasonings = [
        f"As-of close ({as_of_date}) is {as_of_close:.4f} {info.get('currency', 'USD')}; model forecast for next session close is {pred:.4f}.",
        f"Price-model move is {move_abs:+.4f} ({move_pct:+.2f}%) vs latest close => {price_model_bias} bias.",
        f"News sentiment score is {news_score:+.3f} ({news_label}) from {headlines_used} headlines / {sources_used} sources.",
        f"News nudge on the price-model move is {sentiment_impact_pct:+.2f} percentage points (mean score × 0.65, clipped to ±0.50 pp); "
        f"price move ({move_pct:+.2f}%) is primary. Overall move {sentiment_adjusted_move_pct:+.2f}% => {sentiment_adjusted_bias} bias.",
        f"Validation (last {len(hist_points)} sessions): direction hit rate {hit_rate:.1f}%, MAE {mae:.4f}, RMSE {rmse:.4f}, MAPE {mape:.2f}%.",
        f"Model agreement standard deviation is {agreement_std:.4f}; tighter agreement means more stability.",
        f"95% interval estimate is [{lo:.4f}, {hi:.4f}] with historical interval hit rate {interval_hit_rate:.1f}%.",
    ]

    methodology = (
        "Forecast blends ARIMA, exponential smoothing, and gradient boosting with a linear anchor. "
        "Free-news sentiment (RSS + VADER) adds at most ±0.50 percentage points to the model’s expected move "
        "(mean compound score × 0.65, then clipped), so price models carry almost all of the magnitude. "
        "All models use historical daily closes through the latest completed session. "
        "Confidence uses walk-forward performance, model agreement, and interval calibration."
    )

    return NextDayForecastResponse(
        symbol=s,
        name=str(info.get("shortName") or info.get("longName") or s),
        currency=str(info.get("currency") or "USD"),
        as_of_session_date=as_of_date.isoformat(),
        as_of_close=round(as_of_close, 4),
        next_session_hint="Next regular trading session close",
        predicted_next_close=round(pred, 4),
        predicted_move_abs=round(move_abs, 4),
        predicted_move_pct=round(move_pct, 4),
        price_model_bias=price_model_bias,
        sentiment_adjusted_bias=sentiment_adjusted_bias,
        sentiment_adjusted_move_pct=round(sentiment_adjusted_move_pct, 4),
        sentiment_adjusted_next_close=round(float(sentiment_adjusted_next_close), 4),
        news_sentiment_score=news_score,
        news_sentiment_label=news_label,
        news_headlines_used=headlines_used,
        news_sources_used=sources_used,
        news_sample_headlines=sample_headlines,
        news_items=news_items,
        prediction_interval_low=round(lo, 4),
        prediction_interval_high=round(hi, 4),
        confidence_score=confidence,
        confidence_level=conf_level,
        directional_hit_rate_pct=round(hit_rate, 2),
        mae=round(mae, 4),
        rmse=round(rmse, 4),
        mape_pct=round(mape, 4),
        model_agreement_std=round(agreement_std, 4),
        interval_hit_rate_pct=round(interval_hit_rate, 2),
        history_days_used=int(use_n),
        model_components=components,
        reasonings=reasonings,
        methodology=methodology,
        history_last_30=hist_points,
    )


def build_quick_bias(symbol: str, max_sessions: int = 0) -> QuickBiasResponse:
    """Match default next-day forecast: auto history window (0 => up to 1500) and bounded news nudge on expected move."""
    s = _safe_symbol(symbol)
    df, info = _fetch_daily(s)
    if len(df) < 80:
        raise HTTPException(status_code=400, detail="Not enough daily history for a reliable forecast")
    if max_sessions != 0 and (max_sessions < 40 or max_sessions > 1500):
        raise HTTPException(status_code=400, detail="max_sessions must be 0 (auto) or between 40 and 1500")
    if max_sessions == 0:
        use_n = min(len(df), 1500)
    else:
        use_n = min(max_sessions, len(df))

    train = df.tail(use_n)
    closes = train["Close"].astype(float).values
    pred, components, _, _, _ = _build_forecast_from_closes(closes)
    as_of_date = pd.Timestamp(train.index[-1]).date().isoformat()
    as_of_close = float(closes[-1])
    move_pct = (pred - as_of_close) / max(abs(as_of_close), 1e-9) * 100.0
    price_model_bias = "bullish" if pred > as_of_close else "bearish" if pred < as_of_close else "neutral"

    company_name = str(info.get("shortName") or info.get("longName") or s)
    news_score, _, _, _, _, _ = _fetch_news_sentiment(s, company_name)
    sentiment_impact_pct = float(np.clip(news_score * 0.65, -0.5, 0.5))
    overall_move_pct = float(move_pct + sentiment_impact_pct)
    overall_close = as_of_close * (1.0 + overall_move_pct / 100.0)
    bias = (
        "bullish" if overall_move_pct > 0 else "bearish" if overall_move_pct < 0 else "neutral"
    )

    agreement_std = float(np.std([c.predicted_close for c in components])) if len(components) > 1 else 0.0
    score_agree = max(0.0, 100.0 - min(100.0, (agreement_std / max(abs(as_of_close), 1e-9)) * 1500.0))
    confidence = round(0.5 * score_agree + 50.0, 2)
    return QuickBiasResponse(
        symbol=s,
        name=str(info.get("shortName") or info.get("longName") or s),
        currency=str(info.get("currency") or "USD"),
        as_of_session_date=as_of_date,
        as_of_close=round(as_of_close, 4),
        predicted_next_close=round(float(overall_close), 4),
        predicted_move_pct=round(overall_move_pct, 4),
        bias=bias,
        price_model_predicted_close=round(pred, 4),
        price_model_move_pct=round(move_pct, 4),
        price_model_bias=price_model_bias,
        news_sentiment_score=news_score,
        history_days_used=int(use_n),
        confidence_score=confidence,
    )


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "time": datetime.now(timezone.utc).isoformat()}


@app.get("/api/next-day-forecast/{symbol}", response_model=NextDayForecastResponse)
def next_day_forecast(symbol: str, max_sessions: int = 0):
    try:
        return build_next_day_forecast(symbol, max_sessions=max_sessions)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@app.get("/api/quick-bias/{symbol}", response_model=QuickBiasResponse)
def quick_bias(symbol: str, max_sessions: int = 0):
    try:
        return build_quick_bias(symbol, max_sessions=max_sessions)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


def main():
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    main()
