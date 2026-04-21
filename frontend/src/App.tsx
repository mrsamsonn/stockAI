import { type FormEvent, useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { type NextDayForecastResponse, type QuickBiasResponse, fetchNextDayForecast, fetchQuickBias } from "./api";

function biasColor(bias: string): string {
  if (bias === "bullish") return "var(--green)";
  if (bias === "bearish") return "var(--red)";
  return "var(--muted)";
}

const WATCH_BY_SECTOR: Record<string, string[]> = {
  "Index Funds / ETFs": ["SPY", "VOO", "IVV", "QQQ", "VTI", "DIA", "IWM"],
  Technology: ["AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMD", "TSM"],
  "AI / Emerging Tech": ["SOUN", "PLTR", "SMCI"],
  Finance: ["JPM", "BAC", "WFC", "GS", "MS", "V", "MA"],
  Healthcare: ["LLY", "JNJ", "PFE", "MRK", "ABBV", "UNH", "NVO"],
  Consumer: ["AMZN", "TSLA", "WMT", "COST", "HD", "MCD", "NKE"],
  Energy: ["XOM", "CVX", "SHEL", "BP", "SLB", "COP"],
  Industrials: ["CAT", "GE", "BA", "UNP", "DE", "HON"],
  REITs: ["O", "PLD", "SPG", "AMT", "EQIX", "CCI", "MAIN"],
};

const CUSTOM_WATCHLIST_KEY = "stockai.customWatchlist.v1";

function normalizeSymbol(raw: string): string {
  return raw.trim().toUpperCase().replace(/[^A-Z0-9.-]/g, "");
}

export default function App() {
  const [symbolInput, setSymbolInput] = useState("AAPL");
  const [maxSessions, setMaxSessions] = useState(0);
  const [data, setData] = useState<NextDayForecastResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [quickMap, setQuickMap] = useState<Record<string, QuickBiasResponse | { error: true }>>({});
  const [watchLoading, setWatchLoading] = useState(false);
  const [customInput, setCustomInput] = useState("");
  const [customWatchlist, setCustomWatchlist] = useState<string[]>(() => {
    try {
      const raw = localStorage.getItem(CUSTOM_WATCHLIST_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw) as unknown;
      if (!Array.isArray(parsed)) return [];
      const cleaned = parsed
        .map((x) => (typeof x === "string" ? normalizeSymbol(x) : ""))
        .filter((x) => !!x);
      return Array.from(new Set(cleaned));
    } catch {
      return [];
    }
  });

  useEffect(() => {
    localStorage.setItem(CUSTOM_WATCHLIST_KEY, JSON.stringify(customWatchlist));
  }, [customWatchlist]);

  const watchBySectorSorted = useMemo(() => {
    const conf = (sym: string): number => {
      const q = quickMap[sym];
      if (!q || "error" in q) return -1;
      return q.confidence_score;
    };
    const next: Record<string, string[]> = {};
    for (const [sector, stocks] of Object.entries(WATCH_BY_SECTOR)) {
      next[sector] = [...stocks].sort((a, b) => {
        const ca = conf(a);
        const cb = conf(b);
        if (cb !== ca) return cb - ca;
        return a.localeCompare(b);
      });
    }
    return next;
  }, [quickMap]);

  const runForecast = async (sym: string) => {
    setLoading(true);
    setErr(null);
    try {
      const res = await fetchNextDayForecast(sym, maxSessions);
      setData(res);
    } catch (e) {
      setData(null);
      setErr(e instanceof Error ? e.message : "Failed to fetch forecast");
    } finally {
      setLoading(false);
    }
  };

  const fetchQuickForSymbol = async (sym: string) => {
    try {
      const q = await fetchQuickBias(sym, 0);
      setQuickMap((prev) => ({ ...prev, [sym]: q }));
    } catch {
      setQuickMap((prev) => ({ ...prev, [sym]: { error: true } }));
    }
  };

  const loadWatchlist = async () => {
    setWatchLoading(true);
    const symbols = Array.from(new Set([...Object.values(watchBySectorSorted).flat(), ...customWatchlist]));
    const pairs = await Promise.all(
      symbols.map(async (s) => {
        try {
          const q = await fetchQuickBias(s, 0);
          return [s, q] as const;
        } catch {
          return [s, { error: true } as const] as const;
        }
      }),
    );
    const out: Record<string, QuickBiasResponse | { error: true }> = {};
    for (const [s, v] of pairs) out[s] = v;
    setQuickMap(out);
    setWatchLoading(false);
  };

  const addCustomSymbol = async () => {
    const sym = normalizeSymbol(customInput);
    if (!sym) return;
    setCustomInput("");
    let added = false;
    setCustomWatchlist((prev) => {
      if (prev.includes(sym)) return prev;
      added = true;
      return [...prev, sym];
    });
    if (added) {
      await fetchQuickForSymbol(sym);
    }
  };

  const removeCustomSymbol = (sym: string) => {
    setCustomWatchlist((prev) => prev.filter((s) => s !== sym));
  };

  const moveCustomSymbol = (idx: number, dir: -1 | 1) => {
    setCustomWatchlist((prev) => {
      const nextIdx = idx + dir;
      if (nextIdx < 0 || nextIdx >= prev.length) return prev;
      const out = [...prev];
      const [item] = out.splice(idx, 1);
      out.splice(nextIdx, 0, item);
      return out;
    });
  };

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    const s = symbolInput.trim().toUpperCase();
    if (!s) return;
    void runForecast(s);
  };

  const chartRows = useMemo(() => {
    if (!data) return [];
    return data.history_last_30.map((p) => ({
      date: p.session_date.slice(5),
      fullDate: p.session_date,
      prediction: p.predicted_close,
      actual: p.actual_close,
      isWin: p.is_direction_win,
      predBias: p.predicted_bias,
      actBias: p.actual_bias,
      open: p.actual_open,
    }));
  }, [data]);

  const chartYDomain = useMemo((): [number, number] => {
    if (chartRows.length === 0) return [0, 1];
    const vals = chartRows.flatMap((r) => [r.prediction, r.actual]).filter((v) => Number.isFinite(v));
    const lo = Math.min(...vals);
    const hi = Math.max(...vals);
    const span = hi - lo;
    const pad = span > 0 ? span * 0.08 : Math.max(1, Math.abs(hi) * 0.02);
    return [lo - pad, hi + pad];
  }, [chartRows]);

  return (
    <div className="container" style={{ display: "grid", gridTemplateColumns: sidebarOpen ? "330px 1fr" : "34px 1fr", gap: "0.9rem" }}>
      <aside className="card" style={{ padding: sidebarOpen ? "0.7rem" : "0.4rem", overflow: "hidden", height: "fit-content", position: "sticky", top: 12 }}>
        <button
          type="button"
          onClick={() => setSidebarOpen((v) => !v)}
          title={sidebarOpen ? "Hide stock list" : "Show stock list"}
          style={{
            width: "100%",
            border: "1px solid var(--border)",
            background: "transparent",
            color: "var(--text)",
            borderRadius: 8,
            padding: "0.35rem",
            cursor: "pointer",
            marginBottom: sidebarOpen ? "0.6rem" : 0,
          }}
        >
          {sidebarOpen ? "◀ Hide" : "▶"}
        </button>
        {sidebarOpen && (
          <>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.6rem" }}>
              <div style={{ fontWeight: 700 }}>Stocks by sector</div>
              <button
                type="button"
                onClick={() => void loadWatchlist()}
                disabled={watchLoading}
                style={{ border: "1px solid var(--border)", background: "transparent", color: "var(--text)", borderRadius: 8, padding: "0.25rem 0.5rem", cursor: "pointer" }}
              >
                {watchLoading ? "Loading..." : "Refresh"}
              </button>
            </div>
            <div style={{ display: "grid", gap: "0.55rem" }}>
              <details open>
                <summary style={{ cursor: "pointer", fontWeight: 700, marginBottom: "0.35rem" }}>Custom watchlist</summary>
                <div style={{ display: "grid", gap: "0.38rem", marginBottom: "0.45rem" }}>
                  <div style={{ display: "flex", gap: "0.3rem" }}>
                    <input
                      value={customInput}
                      onChange={(e) => setCustomInput(e.target.value)}
                      placeholder="Add ticker (e.g. TSLA)"
                      className="mono"
                      style={{
                        flex: 1,
                        background: "#0f1728",
                        color: "var(--text)",
                        border: "1px solid var(--border)",
                        borderRadius: 8,
                        padding: "0.36rem 0.5rem",
                      }}
                    />
                    <button
                      type="button"
                      onClick={() => void addCustomSymbol()}
                      style={{
                        border: "1px solid var(--border)",
                        background: "transparent",
                        color: "var(--text)",
                        borderRadius: 8,
                        padding: "0.3rem 0.45rem",
                        cursor: "pointer",
                      }}
                    >
                      Add
                    </button>
                  </div>
                  {customWatchlist.length === 0 && (
                    <div style={{ fontSize: "0.72rem", color: "var(--muted)" }}>No custom symbols yet.</div>
                  )}
                  {customWatchlist.map((s, idx) => {
                    const q = quickMap[s];
                    let bg = "rgba(142,160,191,0.08)";
                    let border = "rgba(142,160,191,0.35)";
                    let biasLabel = "";
                    let expectedMoveLabel: string | null = null;
                    let actualMoveLabel: string | null = null;
                    let confLabel: string | null = null;
                    if (q && "error" in q) {
                      bg = "rgba(239,68,68,0.08)";
                      border = "rgba(239,68,68,0.4)";
                      biasLabel = "error";
                    } else if (q) {
                      if (q.bias === "bullish") {
                        bg = "rgba(34,197,94,0.14)";
                        border = "rgba(34,197,94,0.45)";
                      } else if (q.bias === "bearish") {
                        bg = "rgba(239,68,68,0.14)";
                        border = "rgba(239,68,68,0.45)";
                      }
                      biasLabel = q.bias === "bullish" ? "Bullish" : q.bias === "bearish" ? "Bearish" : "Neutral";
                      const p = q.predicted_move_pct;
                      expectedMoveLabel =
                        q.bias === "bullish"
                          ? `expected up +${Math.abs(p).toFixed(2)}%`
                          : q.bias === "bearish"
                            ? `expected down -${Math.abs(p).toFixed(2)}%`
                            : `expected ${p >= 0 ? "+" : ""}${p.toFixed(2)}%`;
                      const a = q.actual_last_move_pct;
                      actualMoveLabel = `actual ${a >= 0 ? "+" : ""}${a.toFixed(2)}%`;
                      confLabel = `Confidence ${q.confidence_score.toFixed(1)}%`;
                    } else {
                      biasLabel = "click refresh";
                    }
                    return (
                      <div
                        key={s}
                        style={{
                          borderRadius: 8,
                          border: `1px solid ${border}`,
                          background: bg,
                          color: "var(--text)",
                          padding: "0.42rem 0.5rem",
                          display: "grid",
                          gap: "0.3rem",
                        }}
                      >
                        <div style={{ display: "flex", justifyContent: "space-between", gap: "0.3rem", alignItems: "center" }}>
                          <button
                            type="button"
                            onClick={() => {
                              setSymbolInput(s);
                              void runForecast(s);
                            }}
                            className="mono"
                            style={{
                              fontWeight: 700,
                              border: "none",
                              background: "transparent",
                              color: "var(--text)",
                              padding: 0,
                              cursor: "pointer",
                            }}
                          >
                            {s}
                          </button>
                          <div style={{ display: "flex", gap: "0.2rem" }}>
                            <button type="button" onClick={() => moveCustomSymbol(idx, -1)} disabled={idx === 0} style={{ borderRadius: 6, border: "1px solid var(--border)", background: "transparent", color: "var(--text)", cursor: "pointer" }}>↑</button>
                            <button type="button" onClick={() => moveCustomSymbol(idx, 1)} disabled={idx === customWatchlist.length - 1} style={{ borderRadius: 6, border: "1px solid var(--border)", background: "transparent", color: "var(--text)", cursor: "pointer" }}>↓</button>
                            <button type="button" onClick={() => removeCustomSymbol(s)} style={{ borderRadius: 6, border: "1px solid var(--border)", background: "transparent", color: "var(--text)", cursor: "pointer" }}>✕</button>
                          </div>
                        </div>
                        <div style={{ fontSize: "0.72rem", color: "var(--muted)", lineHeight: 1.35 }}>
                          <div>{biasLabel}</div>
                          {expectedMoveLabel !== null && actualMoveLabel !== null && (
                            <div className="mono" style={{ display: "flex", justifyContent: "space-between", gap: "0.45rem" }}>
                              <span>{expectedMoveLabel}</span>
                              <span>{actualMoveLabel}</span>
                            </div>
                          )}
                          {confLabel !== null && <div className="mono">{confLabel}</div>}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </details>
              {Object.entries(watchBySectorSorted).map(([sector, stocks]) => (
                <details key={sector} open>
                  <summary style={{ cursor: "pointer", fontWeight: 600, color: "var(--muted)", marginBottom: "0.35rem" }}>{sector}</summary>
                  <div style={{ display: "grid", gap: "0.28rem" }}>
                    {stocks.map((s) => {
                      const q = quickMap[s];
                      let bg = "rgba(142,160,191,0.08)";
                      let border = "rgba(142,160,191,0.35)";
                      let biasLabel = "";
                      let expectedMoveLabel: string | null = null;
                      let actualMoveLabel: string | null = null;
                      let confLabel: string | null = null;
                      if (q && "error" in q) {
                        bg = "rgba(239,68,68,0.08)";
                        border = "rgba(239,68,68,0.4)";
                        biasLabel = "error";
                      } else if (q) {
                        if (q.bias === "bullish") {
                          bg = "rgba(34,197,94,0.14)";
                          border = "rgba(34,197,94,0.45)";
                        } else if (q.bias === "bearish") {
                          bg = "rgba(239,68,68,0.14)";
                          border = "rgba(239,68,68,0.45)";
                        }
                        biasLabel = q.bias === "bullish" ? "Bullish" : q.bias === "bearish" ? "Bearish" : "Neutral";
                        const p = q.predicted_move_pct;
                        expectedMoveLabel =
                          q.bias === "bullish"
                            ? `expected up +${Math.abs(p).toFixed(2)}%`
                            : q.bias === "bearish"
                              ? `expected down -${Math.abs(p).toFixed(2)}%`
                              : `expected ${p >= 0 ? "+" : ""}${p.toFixed(2)}%`;
                        const a = q.actual_last_move_pct;
                        actualMoveLabel = `actual ${a >= 0 ? "+" : ""}${a.toFixed(2)}%`;
                        confLabel = `Confidence ${q.confidence_score.toFixed(1)}%`;
                      } else {
                        biasLabel = "click to load";
                      }
                      return (
                        <button
                          key={s}
                          type="button"
                          onClick={() => {
                            setSymbolInput(s);
                            void runForecast(s);
                          }}
                          style={{
                            textAlign: "left",
                            borderRadius: 8,
                            border: `1px solid ${border}`,
                            background: bg,
                            color: "var(--text)",
                            padding: "0.42rem 0.5rem",
                            cursor: "pointer",
                          }}
                        >
                          <div className="mono" style={{ fontWeight: 700 }}>{s}</div>
                          <div style={{ fontSize: "0.72rem", color: "var(--muted)", lineHeight: 1.35 }}>
                            <div>{biasLabel}</div>
                            {expectedMoveLabel !== null && actualMoveLabel !== null && (
                              <div className="mono" style={{ display: "flex", justifyContent: "space-between", gap: "0.45rem" }}>
                                <span>{expectedMoveLabel}</span>
                                <span>{actualMoveLabel}</span>
                              </div>
                            )}
                            {confLabel !== null && <div className="mono">{confLabel}</div>}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </details>
              ))}
            </div>
          </>
        )}
      </aside>
      <main>
      <h1 style={{ margin: "0 0 0.35rem", fontSize: "1.8rem" }}>StockAI — Next-Day Forecast</h1>
      <p style={{ margin: "0 0 1.2rem", color: "var(--muted)", maxWidth: 900 }}>
        Uses free Yahoo data (<span className="mono">yfinance</span>): <strong style={{ color: "var(--text)" }}>lagging</strong> daily closes drive most of the next-close
        forecast (trend / levels); <strong style={{ color: "var(--text)" }}>leading</strong> RSS headlines (VADER) add a bounded tilt to the expected move, with a slightly
        wider cap when short-term volatility is elevated or volume looks thin vs its recent median. Fundamentals, macro, crowding, and ownership are{" "}
        <strong style={{ color: "var(--text)" }}>not</strong> modeled—see context notes after you run a forecast. Includes confidence, model breakdown, and 30-day validation.
      </p>

      <form onSubmit={onSubmit} className="card" style={{ padding: "0.9rem", marginBottom: "1rem", display: "flex", gap: "0.7rem", flexWrap: "wrap" }}>
        <label style={{ display: "flex", flexDirection: "column", gap: "0.2rem", fontSize: "0.78rem", color: "var(--muted)" }}>
          Ticker
          <input
            className="mono"
            value={symbolInput}
            onChange={(e) => setSymbolInput(e.target.value)}
            style={{ background: "#0f1728", color: "var(--text)", border: "1px solid var(--border)", borderRadius: 8, padding: "0.52rem 0.7rem" }}
          />
        </label>
        <label style={{ display: "flex", flexDirection: "column", gap: "0.2rem", fontSize: "0.78rem", color: "var(--muted)" }}>
          Max history days (0=auto)
          <input
            type="number"
            min={0}
            max={1500}
            className="mono"
            value={maxSessions}
            onChange={(e) => setMaxSessions(Math.max(0, Number(e.target.value) || 0))}
            style={{ width: 130, background: "#0f1728", color: "var(--text)", border: "1px solid var(--border)", borderRadius: 8, padding: "0.52rem 0.7rem" }}
          />
        </label>
        <button
          type="submit"
          disabled={loading}
          style={{ alignSelf: "end", borderRadius: 8, border: "none", background: "var(--blue)", color: "white", padding: "0.58rem 1rem", fontWeight: 600 }}
        >
          {loading ? "Running..." : "Forecast Next Day"}
        </button>
      </form>

      {err && (
        <div className="card" style={{ padding: "0.85rem 1rem", marginBottom: "1rem", borderColor: "rgba(239,68,68,0.5)", color: "#fecaca" }}>
          {err}
        </div>
      )}

      {data && (
        <>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(210px, 1fr))", gap: "0.75rem", marginBottom: "1rem" }}>
            <K label="As Of Session" value={data.as_of_session_date} />
            <K label="As Of Close" value={`${data.currency} ${data.as_of_close.toFixed(2)}`} />
            <K
              label="Overall next close (models + news)"
              value={`${data.currency} ${data.sentiment_adjusted_next_close.toFixed(2)}`}
            />
            <K
              label="Overall expected move"
              value={`${data.sentiment_adjusted_move_pct >= 0 ? "+" : ""}${data.sentiment_adjusted_move_pct.toFixed(2)}% vs last close`}
            />
            <K
              label="Overall bias"
              value={`${data.sentiment_adjusted_bias} (${data.sentiment_adjusted_move_pct >= 0 ? "+" : ""}${data.sentiment_adjusted_move_pct.toFixed(2)}%)`}
              valueColor={biasColor(data.sentiment_adjusted_bias)}
            />
            <K label="20d ann. volatility (closes)" value={`${data.annualized_volatility_20d_pct.toFixed(1)}%`} />
            <K label="Last vol vs ~60d median" value={`${data.volume_last_vs_median_60d.toFixed(2)}×`} />
            <K
              label="News nudge (on move %)"
              value={`${(data.sentiment_adjusted_move_pct - data.predicted_move_pct >= 0 ? "+" : "")}${(data.sentiment_adjusted_move_pct - data.predicted_move_pct).toFixed(2)} pp · cap ±${data.news_nudge_cap_pp.toFixed(2)} pp (×${data.news_nudge_score_multiplier.toFixed(2)} on score)`}
            />
            <K label="Price-only next close (ensemble)" value={`${data.currency} ${data.predicted_next_close.toFixed(2)}`} />
            <K
              label="Price-only move"
              value={`${data.predicted_move_abs >= 0 ? "+" : ""}${data.predicted_move_abs.toFixed(2)} (${data.predicted_move_pct >= 0 ? "+" : ""}${data.predicted_move_pct.toFixed(2)}%)`}
            />
            <K label="Price-model bias" value={data.price_model_bias} valueColor={biasColor(data.price_model_bias)} />
            <K label="Confidence (estimated)" value={`${data.confidence_score.toFixed(1)}% (${data.confidence_level})`} />
            <K
              label="News sentiment"
              value={`${data.news_sentiment_label} (${data.news_sentiment_score >= 0 ? "+" : ""}${data.news_sentiment_score.toFixed(3)})`}
              valueColor={biasColor(data.news_sentiment_label)}
            />
            <K label="News coverage used" value={`${data.news_headlines_used} headlines / ${data.news_sources_used} sources`} />
            <K label="Directional Hit Rate" value={`${data.directional_hit_rate_pct.toFixed(1)}%`} />
            <K label="MAE / RMSE / MAPE" value={`${data.mae.toFixed(2)} / ${data.rmse.toFixed(2)} / ${data.mape_pct.toFixed(2)}%`} />
            <K label="Model Agreement (std)" value={data.model_agreement_std.toFixed(4)} />
            <K label="95% Interval" value={`${data.prediction_interval_low.toFixed(2)} to ${data.prediction_interval_high.toFixed(2)}`} />
            <K label="Interval Hit Rate" value={`${data.interval_hit_rate_pct.toFixed(1)}%`} />
            <K label="History Days Used" value={String(data.history_days_used)} />
          </div>

          <div className="card" style={{ padding: "0.95rem 1rem", marginBottom: "1rem" }}>
            <div style={{ fontWeight: 700, marginBottom: "0.4rem" }}>Leading vs lagging — and what we do not model</div>
            <ul style={{ margin: 0, paddingLeft: "1.1rem", lineHeight: 1.55 }}>
              {data.context_notes.map((t, i) => (
                <li key={i}>{t}</li>
              ))}
            </ul>
          </div>

          <div className="card" style={{ padding: "0.95rem 1rem", marginBottom: "1rem" }}>
            <div style={{ fontWeight: 700, marginBottom: "0.4rem" }}>Why this prediction?</div>
            <ul style={{ margin: 0, paddingLeft: "1.1rem", lineHeight: 1.5 }}>
              {data.reasonings.map((r, i) => (
                <li key={i}>{r}</li>
              ))}
            </ul>
            {data.news_sample_headlines.length > 0 && (
              <>
                <div style={{ fontWeight: 700, marginTop: "0.7rem", marginBottom: "0.3rem" }}>Sample headlines used for sentiment</div>
                <ul style={{ margin: 0, paddingLeft: "1.1rem", lineHeight: 1.45, color: "var(--muted)", fontSize: "0.88rem" }}>
                  {data.news_sample_headlines.slice(0, 5).map((h, i) => (
                    <li key={i}>{h}</li>
                  ))}
                </ul>
              </>
            )}
          </div>

          <div className="card" style={{ padding: "1rem", marginBottom: "1rem" }}>
            <div style={{ fontWeight: 700, marginBottom: "0.5rem" }}>Past 30 Sessions — Prediction vs Actual (Confidence Evidence)</div>
            <div
              style={{
                marginBottom: "0.7rem",
                padding: "0.55rem 0.75rem",
                borderRadius: 8,
                background: "rgba(34,197,94,0.09)",
                border: "1px solid rgba(34,197,94,0.35)",
                fontSize: "0.86rem",
              }}
            >
              <strong>Historical win rate:</strong> {data.directional_hit_rate_pct.toFixed(1)}%
              <span style={{ color: "var(--muted)" }}>
                {" "}
                (directional bias match over the last {data.history_last_30.length} sessions)
              </span>
            </div>
            <div style={{ height: 350 }}>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartRows} margin={{ top: 8, right: 8, left: 0, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#2a3650" />
                  <XAxis dataKey="date" minTickGap={8} stroke="#8ea0bf" tick={{ fontSize: 10 }} />
                  <YAxis
                    stroke="#8ea0bf"
                    tick={{ fontSize: 10 }}
                    domain={chartYDomain}
                    allowDataOverflow
                    tickFormatter={(v) => Number(v).toFixed(2)}
                  />
                  <Tooltip
                    contentStyle={{ background: "#111827", border: "1px solid var(--border)", borderRadius: 8 }}
                    labelFormatter={(_, p) => {
                      const row = p?.[0]?.payload as { fullDate?: string; predBias?: string; actBias?: string; isWin?: boolean | null } | undefined;
                      if (!row) return "";
                      const w = row.isWin === true ? "win" : row.isWin === false ? "miss" : "ungraded";
                      return `${row.fullDate} | pred ${row.predBias} | actual ${row.actBias} | ${w}`;
                    }}
                  />
                  <Legend />
                  <Line type="monotone" dataKey="prediction" name="Prediction close" stroke="var(--blue)" dot={false} strokeWidth={2.2} />
                  <Line
                    type="monotone"
                    dataKey="actual"
                    name="Actual close"
                    stroke="var(--green)"
                    strokeWidth={2}
                    dot={(props) => {
                      const { cx, cy, payload } = props as { cx?: number; cy?: number; payload?: { isWin?: boolean | null } };
                      if (typeof cx !== "number" || typeof cy !== "number") {
                        return <circle cx={0} cy={0} r={0} fill="transparent" />;
                      }
                      const fill = payload?.isWin === true ? "#22c55e" : payload?.isWin === false ? "#ef4444" : "#9ca3af";
                      return <circle cx={cx} cy={cy} r={3} fill={fill} stroke="#0f172a" strokeWidth={1} />;
                    }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div style={{ marginTop: "0.5rem", fontSize: "0.78rem", color: "var(--muted)" }}>
              ● Green = directional win (predicted bias matches actual bias), ● red = miss, ● gray = ungraded.
            </div>
          </div>

          {data.news_items.length > 0 && (
            <div className="card" style={{ padding: "0.95rem 1rem", marginBottom: "1rem" }}>
              <div style={{ fontWeight: 700, marginBottom: "0.45rem" }}>Headlines and sources used for sentiment</div>
              <div style={{ fontSize: "0.8rem", color: "var(--muted)", marginBottom: "0.55rem" }}>
                Sorted in fetch order from free RSS sources. Sentiment score is VADER compound (-1 to +1).
              </div>
              <div style={{ display: "grid", gap: "0.45rem" }}>
                {data.news_items.map((n, i) => (
                  <div
                    key={`${n.source}-${i}`}
                    style={{
                      border: "1px solid var(--border)",
                      borderRadius: 8,
                      padding: "0.55rem 0.65rem",
                      background:
                        n.sentiment_score > 0
                          ? "rgba(34,197,94,0.07)"
                          : n.sentiment_score < 0
                            ? "rgba(239,68,68,0.07)"
                            : "rgba(142,160,191,0.06)",
                    }}
                  >
                    <div style={{ fontSize: "0.89rem", lineHeight: 1.35 }}>{n.headline}</div>
                    <div style={{ marginTop: "0.2rem", fontSize: "0.76rem", color: "var(--muted)" }}>
                      Source: <span className="mono">{n.source}</span> · Score:{" "}
                      <span className="mono">{n.sentiment_score >= 0 ? "+" : ""}{n.sentiment_score.toFixed(3)}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="card" style={{ padding: "0.95rem 1rem", marginBottom: "1rem" }}>
            <div style={{ fontWeight: 700, marginBottom: "0.4rem" }}>Model Components</div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill,minmax(240px,1fr))", gap: "0.45rem 0.8rem" }}>
              {data.model_components.map((m) => (
                <div key={m.model} style={{ fontSize: "0.9rem" }}>
                  <span className="mono">{m.model}</span>: {m.predicted_close.toFixed(4)} ({(m.weight * 100).toFixed(0)}% weight)
                </div>
              ))}
            </div>
          </div>

          <p style={{ marginTop: "1rem", color: "var(--muted)", fontSize: "0.82rem" }}>{data.methodology}</p>
        </>
      )}
      </main>
    </div>
  );
}

function K({ label, value, valueColor }: { label: string; value: string; valueColor?: string }) {
  return (
    <div className="card" style={{ padding: "0.8rem 0.9rem" }}>
      <div style={{ color: "var(--muted)", fontSize: "0.72rem", marginBottom: "0.25rem" }}>{label}</div>
      <div className="mono" style={{ fontWeight: 700, color: valueColor ?? "var(--text)" }}>
        {value}
      </div>
    </div>
  );
}
