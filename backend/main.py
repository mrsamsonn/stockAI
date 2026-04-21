"""
Next-day stock close forecast API.

Free data source:
- Yahoo Finance via yfinance (free, often delayed depending on exchange).

Forecasting stack (all free/open-source):
- ARIMA (statsmodels)
- Holt exponential smoothing (statsmodels)
- HistGradientBoostingRegressor (scikit-learn)
- Linear trend anchor

Framing:
- Historical prices are treated as a *lagging* pillar (trend / levels from completed sessions).
- News sentiment is a *leading* tilt on the very next step: bounded in percentage points, with
  modest extra room when short-term volatility is elevated or recent volume is thin vs median.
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
    annualized_volatility_20d_pct: float
    volume_last_vs_median_60d: float
    news_nudge_cap_pp: float
    news_nudge_score_multiplier: float
    context_notes: List[str]


class QuickBiasResponse(BaseModel):
    """Quick watchlist payload: headline fields match the full forecast (overall = models + news nudge)."""

    symbol: str
    name: str
    currency: str
    as_of_session_date: str
    as_of_close: float
    predicted_next_close: float
    predicted_move_pct: float
    actual_last_move_pct: float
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


def _market_context(train: pd.DataFrame) -> dict[str, Any]:
    """Recent volatility + volume vs median as free proxies for regime and tradability."""
    close = train["Close"].astype(float)
    vol_s = train["Volume"].astype(float)
    rets = close.pct_change().dropna()
    if len(rets) < 3:
        dv20 = 0.015
        dv60 = 0.015
    else:
        tail20 = rets.tail(min(20, len(rets)))
        dv20 = float(tail20.std())
        tail60 = rets.tail(min(60, len(rets)))
        dv60 = float(tail60.std()) if len(tail60) >= 8 else dv20
    vol_ratio = float(np.clip(dv20 / max(dv60, 1e-12), 0.25, 4.0))
    ann20 = float(dv20 * np.sqrt(252.0) * 100.0)

    med_window = min(60, max(20, len(vol_s)))
    med_v = float(vol_s.tail(med_window).median()) if len(vol_s) >= 5 else float(vol_s.median())
    last_v = float(vol_s.iloc[-1])
    vr = float(last_v / max(med_v, 1.0))

    if vr < 0.45:
        liq_txt = "Last session volume is below its recent median (lighter tape; headlines can move price more per dollar traded)."
    elif vr > 1.65:
        liq_txt = "Last session volume is elevated vs its recent median (heavier two-way flow)."
    else:
        liq_txt = "Last session volume is near a typical range vs its recent median."

    return {
        "daily_vol_20": dv20,
        "daily_vol_60": dv60,
        "vol_ratio_20_60": vol_ratio,
        "ann_vol_20_pct": ann20,
        "volume_ratio_last_median": vr,
        "liquidity_sentence": liq_txt,
    }


def _sentiment_nudge_from_score(news_score: float, ctx: dict[str, Any]) -> Tuple[float, float, float]:
    """
    Leading-news tilt (percentage points on total expected move).
    Cap and multiplier rise modestly when 20d vol runs above 60d vol or volume is thin—
    aligning with sentiment as a short-term driver without overpowering the lagging price stack.
    """
    vol_r = float(ctx["vol_ratio_20_60"])
    vr = float(ctx["volume_ratio_last_median"])
    vol_stretch = float(np.clip((vol_r - 0.55) / 1.0, 0.0, 1.2))
    cap_base = 0.42 + 0.36 * vol_stretch
    liq_stretch = float(np.clip(1.05 / max(vr, 0.28), 1.0, 1.32))
    cap = float(np.clip(cap_base * liq_stretch, 0.38, 1.02))
    mult = float(np.clip(0.58 + 0.28 * vol_stretch, 0.52, 0.95) * min(1.12, liq_stretch))
    raw = float(news_score * mult)
    impact = float(np.clip(raw, -cap, cap))
    return impact, cap, mult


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
    ctx = _market_context(train)
    sentiment_impact_pct, nudge_cap, nudge_mult = _sentiment_nudge_from_score(news_score, ctx)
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

    regime_pen = 0.0
    if float(ctx["vol_ratio_20_60"]) > 1.45:
        regime_pen += 2.0
    if float(ctx["volume_ratio_last_median"]) < 0.35:
        regime_pen += 2.5
    if float(ctx["volume_ratio_last_median"]) > 2.2:
        regime_pen += 1.0
    confidence = round(float(np.clip(confidence - regime_pen, 0.0, 100.0)), 2)

    if confidence >= 75:
        conf_level = "high"
    elif confidence >= 55:
        conf_level = "medium"
    else:
        conf_level = "low"

    reasonings = [
        f"As-of close ({as_of_date}) is {as_of_close:.4f} {info.get('currency', 'USD')}; lagging price stack forecasts next session close at {pred:.4f}.",
        f"Lagging signal: price-model move {move_abs:+.4f} ({move_pct:+.2f}%) vs latest close => {price_model_bias} bias (trend/levels from history).",
        f"Leading signal: news sentiment {news_score:+.3f} ({news_label}) from {headlines_used} headlines / {sources_used} sources.",
        f"News nudge (leading tilt) is {sentiment_impact_pct:+.2f} pp on expected move (score × {nudge_mult:.2f}, clipped to ±{nudge_cap:.2f} pp; "
        f"cap widens slightly when 20d vol > 60d vol or volume is thin). Overall move {sentiment_adjusted_move_pct:+.2f}% => {sentiment_adjusted_bias} bias.",
        f"Free proxies: ~{ctx['ann_vol_20_pct']:.1f}% ann. vol (20d closes), last volume {ctx['volume_ratio_last_median']:.2f}× vs {min(60, len(train))}d median. {ctx['liquidity_sentence']}",
        f"Validation (last {len(hist_points)} sessions): direction hit rate {hit_rate:.1f}%, MAE {mae:.4f}, RMSE {rmse:.4f}, MAPE {mape:.2f}%.",
        f"Model agreement standard deviation is {agreement_std:.4f}; tighter agreement means more stability.",
        f"95% interval estimate is [{lo:.4f}, {hi:.4f}] with historical interval hit rate {interval_hit_rate:.1f}%.",
    ]

    context_notes = [
        "Lagging pillar: the ensemble is fit on completed daily closes—useful for structure, trend persistence, and rough technical levels.",
        "Leading pillar: headlines tilt the next session’s expected move; weight is still bounded so prices—not stories—carry most of the magnitude.",
        ctx["liquidity_sentence"],
        "Not captured with free data here: earnings/cash-flow trajectory, dividends, macro rates and inflation, crowding/herding, "
        "institutional vs retail ownership, and full order-book depth beyond volume.",
    ]

    methodology = (
        "Daily closes feed a lagging ensemble (ARIMA, exponential smoothing, gradient boosting, linear anchor) for the bulk of the next-close move. "
        "RSS headlines (VADER) provide a leading tilt: a bounded percentage-point nudge whose cap scales up modestly when 20d volatility runs "
        "above 60d volatility or when last-session volume is thin vs its recent median (liquidity proxy). "
        "Confidence blends walk-forward error, model agreement, interval calibration, and small penalties for volatile or very thin-volume regimes. "
        "Fundamentals, behavior, and ownership are not modeled—see context notes in the API/UI."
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
        annualized_volatility_20d_pct=round(float(ctx["ann_vol_20_pct"]), 2),
        volume_last_vs_median_60d=round(float(ctx["volume_ratio_last_median"]), 4),
        news_nudge_cap_pp=round(float(nudge_cap), 4),
        news_nudge_score_multiplier=round(float(nudge_mult), 4),
        context_notes=context_notes,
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
    prior_close = float(closes[-2]) if len(closes) > 1 else as_of_close
    actual_last_move_pct = (as_of_close - prior_close) / max(abs(prior_close), 1e-9) * 100.0
    price_model_bias = "bullish" if pred > as_of_close else "bearish" if pred < as_of_close else "neutral"

    company_name = str(info.get("shortName") or info.get("longName") or s)
    news_score, _, _, _, _, _ = _fetch_news_sentiment(s, company_name)
    ctx = _market_context(train)
    sentiment_impact_pct, _, _ = _sentiment_nudge_from_score(news_score, ctx)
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
        actual_last_move_pct=round(actual_last_move_pct, 4),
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
