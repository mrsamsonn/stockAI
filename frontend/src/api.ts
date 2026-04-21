export type ModelComponent = {
  model: string;
  predicted_close: number;
  weight: number;
};

export type HistoricalPredictionPoint = {
  session_date: string;
  predicted_close: number;
  actual_open: number;
  actual_close: number;
  prior_close: number;
  predicted_bias: "bullish" | "bearish" | "neutral";
  actual_bias: "bullish" | "bearish" | "neutral";
  is_direction_win: boolean | null;
  abs_error: number;
  pct_error: number;
};

export type NextDayForecastResponse = {
  symbol: string;
  name: string;
  currency: string;
  as_of_session_date: string;
  as_of_close: number;
  next_session_hint: string;
  predicted_next_close: number;
  predicted_move_abs: number;
  predicted_move_pct: number;
  price_model_bias: "bullish" | "bearish" | "neutral";
  sentiment_adjusted_bias: "bullish" | "bearish" | "neutral";
  sentiment_adjusted_move_pct: number;
  sentiment_adjusted_next_close: number;
  news_sentiment_score: number;
  news_sentiment_label: "bullish" | "bearish" | "neutral";
  news_headlines_used: number;
  news_sources_used: number;
  news_sample_headlines: string[];
  news_items: NewsSentimentItem[];
  prediction_interval_low: number;
  prediction_interval_high: number;
  confidence_score: number;
  confidence_level: "high" | "medium" | "low";
  directional_hit_rate_pct: number;
  mae: number;
  rmse: number;
  mape_pct: number;
  model_agreement_std: number;
  interval_hit_rate_pct: number;
  history_days_used: number;
  model_components: ModelComponent[];
  reasonings: string[];
  methodology: string;
  history_last_30: HistoricalPredictionPoint[];
  /** ~20d close-to-close volatility, annualized, percent. */
  annualized_volatility_20d_pct: number;
  /** Last session volume / median volume over last up-to-60 sessions. */
  volume_last_vs_median_60d: number;
  /** Absolute cap (percentage points) used when clipping the news nudge. */
  news_nudge_cap_pp: number;
  /** Effective multiplier on mean headline sentiment before clipping. */
  news_nudge_score_multiplier: number;
  /** Leading vs lagging framing + liquidity + limitations. */
  context_notes: string[];
};

export type NewsSentimentItem = {
  headline: string;
  source: string;
  sentiment_score: number;
};

export type QuickBiasResponse = {
  symbol: string;
  name: string;
  currency: string;
  as_of_session_date: string;
  as_of_close: number;
  /** Overall next close (price ensemble + bounded news nudge), same idea as full forecast. */
  predicted_next_close: number;
  predicted_move_pct: number;
  /** Latest completed session move vs prior close. */
  actual_last_move_pct: number;
  /** Overall bias from expected move incl. news. */
  bias: "bullish" | "bearish" | "neutral";
  price_model_predicted_close: number;
  price_model_move_pct: number;
  price_model_bias: "bullish" | "bearish" | "neutral";
  news_sentiment_score: number;
  history_days_used: number;
  confidence_score: number;
};

export async function fetchNextDayForecast(symbol: string, maxSessions: number): Promise<NextDayForecastResponse> {
  const s = encodeURIComponent(symbol.trim().toUpperCase());
  const q = new URLSearchParams({ max_sessions: String(maxSessions) });
  const res = await fetch(`/api/next-day-forecast/${s}?${q.toString()}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    const detail = (err as { detail?: unknown }).detail ?? res.statusText;
    const msg =
      typeof detail === "string"
        ? detail
        : Array.isArray(detail)
          ? detail.map((d) => (typeof d === "object" && d && "msg" in d ? String((d as { msg: string }).msg) : String(d))).join("; ")
          : "Forecast request failed";
    throw new Error(msg);
  }
  return res.json();
}

export async function fetchQuickBias(symbol: string, maxSessions = 0): Promise<QuickBiasResponse> {
  const s = encodeURIComponent(symbol.trim().toUpperCase());
  const q = new URLSearchParams({ max_sessions: String(maxSessions) });
  const res = await fetch(`/api/quick-bias/${s}?${q.toString()}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    const detail = (err as { detail?: string }).detail ?? res.statusText;
    throw new Error(detail || "Quick bias request failed");
  }
  return res.json();
}
