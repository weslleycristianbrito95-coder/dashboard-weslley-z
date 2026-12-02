import html
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytz
from scipy.optimize import brentq
from scipy.stats import norm
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="Viés Macro 15M — RSI vs SMA",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stMetricValue"] { font-size: 1.35rem !important; }
    [data-testid="stMetricLabel"] { font-size: 0.82rem !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Universo
# ----------------------------------------------------------------------------
TICKER_GROUPS: Dict[str, list] = {
    "Índices & ETFs": [
        "^GSPC", "^DJI", "^RUT", "^NDX",
        "SPY", "QQQ", "SMH", "IGV", "XLK", "XLC", "XLY",
        "HYG", "IEF", "SHY",
    ],
    "Bancos & Financeiro": ["KBE", "KRE", "KBWB", "XLF"],
    "Ações": ["AAPL", "NVDA", "MSFT", "AMZN", "MU", "AMD", "TSLA"],
    "Forex": [
        "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "NZDUSD=X",
        "AUDJPY=X", "NZDJPY=X", "USDCHF=X", "MXNUSD=X",
    ],
    "Cripto": ["BTC-USD", "ETH-USD", "SOL-USD", "ICP-USD", "RENDER-USD", "FET-USD", "NEAR-USD"],
    "Volatilidade & Macro": ["^VIX", "DX-Y.NYB"],
}
TICKERS = [t for group in TICKER_GROUPS.values() for t in group]
GROUP_OF = {t: g for g, ts in TICKER_GROUPS.items() for t in ts}

VWAP_ELIGIBLE_TICKERS = {
    "SPY", "QQQ", "SMH", "IGV", "XLK", "XLC", "XLY", "XLF", "KBE", "KRE", "KBWB",
    "HYG", "IEF", "SHY",
    "AAPL", "NVDA", "MSFT", "AMZN", "MU", "AMD", "TSLA",
}

INVERTED_TICKERS = {"^VIX", "DX-Y.NYB", "IEF", "SHY"}
LABELS = {
    "^GSPC": "US500",
    "^DJI": "US30",
    "^RUT": "US2000",
    "^NDX": "USTECH100",
    "^VIX": "VIX (inv)",
    "DX-Y.NYB": "DXY (inv)",
    "IEF": "IEF (inv)",
    "SHY": "SHY (inv)",
}

DEFAULT_RSS_WEIGHTS: Dict[str, float] = {
    "^GSPC": 1.50,
    "^NDX": 1.50,
    "^VIX": 1.50,
    "DX-Y.NYB": 1.25,
    "SPY": 1.25,
    "QQQ": 1.25,
    "HYG": 1.25,
    "XLF": 1.25,
}

CONTRACT_MULTIPLIER = 100

RSI_PERIOD = 14
RSI_MA_PERIOD = 20
EMA_30M_PERIOD = 8
Z_WINDOW = 20
RTH_OPEN_ET = time(9, 30)
RTH_CLOSE_ET = time(16, 0)

TIMEZONE_BRT = pytz.timezone("America/Sao_Paulo")
TIMEZONE_NY = pytz.timezone("America/New_York")

UP, DOWN, AMBER = "#10b981", "#ef4444", "#f59e0b"


def label(ticker: str) -> str:
    return LABELS.get(ticker, ticker.replace("=X", ""))


def stretch(fn, *args, **kwargs):
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        return fn(*args, use_container_width=True, **kwargs)


def _style_map(styler, func, subset):
    fn = getattr(styler, "map", None) or styler.applymap
    return fn(func, subset=subset)


# ----------------------------------------------------------------------------
# Cálculos
# ----------------------------------------------------------------------------
def calculate_rsi_wilder(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

    flat = (avg_gain == 0) & (avg_loss == 0)
    return rsi.where(~flat, 50.0)


def zscore_last(series: pd.Series, window: int = Z_WINDOW) -> float:
    s = series.replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) < window + 1:
        return np.nan
    base = s.iloc[-(window + 1):-1]
    sd = base.std(ddof=1)
    if not np.isfinite(sd) or sd <= 0:
        return np.nan
    return float((s.iloc[-1] - base.mean()) / sd)


def log_range_return(high: pd.Series, low: pd.Series) -> pd.Series:
    rng = (high - low).where(lambda s: s > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(rng / rng.shift(1))


def _rss_regime(rss: float) -> Tuple[str, str]:
    if not np.isfinite(rss):
        return "SEM DADOS", "#888888"
    if rss > 1.0:
        return "RISK-ON FORTE", UP
    if rss >= 0.5:
        return "RISK-ON MODERADO", UP
    if rss > -0.5:
        return "NEUTRO / MISTO", AMBER
    if rss >= -1.0:
        return "RISK-OFF MODERADO", DOWN
    return "RISK-OFF FORTE", DOWN


def calculate_risk_sentiment_score(
    contributions: List[Tuple[str, float, float, float]],
) -> Tuple[float, str, str, pd.DataFrame]:
    valid = [
        (asset, float(z_raw), float(s_i), float(w_i))
        for asset, z_raw, s_i, w_i in contributions
        if np.isfinite(z_raw) and np.isfinite(s_i) and np.isfinite(w_i) and w_i > 0
    ]
    if not valid:
        return np.nan, "SEM DADOS", "#888888", pd.DataFrame()

    weights = np.array([item[3] for item in valid], dtype=float)
    signs = np.array([item[2] for item in valid], dtype=float)
    z_raw_arr = np.array([item[1] for item in valid], dtype=float)
    z_dir_arr = signs * z_raw_arr
    total_w = float(weights.sum())
    rss = float((weights * z_dir_arr).sum() / total_w)

    regime, color = _rss_regime(rss)
    n_valid = len(valid)

    detail_df = pd.DataFrame([
        {
            "Ativo": item[0],
            "s_i": int(item[2]),
            "w_i": item[3],
            "Z_raw": item[1],
            "s_i * Z_i": item[2] * item[1],
            "Contrib. Pond.": (item[3] * item[2] * item[1]) / total_w,
            "Contrib. s/ Pond.": (item[2] * item[1]) / n_valid,
        }
        for item in valid
    ]).sort_values("Contrib. Pond.", ascending=False)

    return rss, regime, color, detail_df


def calculate_unweighted_rss(detail_df: pd.DataFrame) -> Tuple[float, str, str]:
    if detail_df.empty:
        return np.nan, "SEM DADOS", "#888888"
    rss_eq = float(detail_df["s_i * Z_i"].mean())
    regime, color = _rss_regime(rss_eq)
    return rss_eq, regime, color


def build_rss_contribution_figure(
    detail_df: pd.DataFrame, value_col: str = "Contrib. Pond."
) -> go.Figure:
    ordered = detail_df.sort_values(value_col, ascending=True)
    n_assets = len(ordered)
    axis_title = (
        "Contribuição Ponderada para RSS_t"
        if value_col == "Contrib. Pond."
        else "Contribuição sem Ponderação para RSS_t"
    )

    colors = [UP if v >= 0 else DOWN for v in ordered[value_col]]
    fig = go.Figure(
        go.Bar(
            x=ordered[value_col],
            y=ordered["Ativo"],
            orientation="h",
            marker=dict(color=colors),
            text=[
                f"{c:+.4f}  ·  Z {z:+.2f}"
                for c, z in zip(ordered[value_col], ordered["s_i * Z_i"])
            ],
            textposition="outside",
            cliponaxis=False,
            customdata=np.column_stack([
                ordered["s_i * Z_i"], ordered["Z_raw"], ordered["w_i"],
            ]),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Contribuição RSS: %{x:+.4f}<br>"
                "Z direcional (s_i·Z): %{customdata[0]:+.2f}<br>"
                "Z bruto: %{customdata[1]:+.2f}<br>"
                "Peso w_i: %{customdata[2]:.2f}<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="rgba(255,255,255,0.25)")
    fig.update_layout(
        height=max(320, 22 * n_assets + 70),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.02)",
        margin=dict(l=10, r=120, t=24, b=10),
        xaxis=dict(title=axis_title, gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(
            title="",
            type="category",
            categoryorder="array",
            categoryarray=list(ordered["Ativo"]),
            tickmode="array",
            tickvals=list(ordered["Ativo"]),
            ticktext=list(ordered["Ativo"]),
            tickfont=dict(size=10),
        ),
        font=dict(size=11),
    )
    return fig


def _is_ny_rth_open(now_ny: pd.Timestamp) -> bool:
    if now_ny.weekday() >= 5:
        return False
    return RTH_OPEN_ET <= now_ny.time() < RTH_CLOSE_ET


def calculate_rth_anchored_vwap(
    ticker: str,
    df_1m: pd.DataFrame,
    now_ny: pd.Timestamp,
    closed_only: bool,
    is_inverted: bool,
) -> Tuple[float, object]:
    if ticker not in VWAP_ELIGIBLE_TICKERS:
        return np.nan, np.nan

    required_cols = {"High", "Low", "Close", "Volume"}
    if df_1m.empty or not required_cols.issubset(df_1m.columns):
        return np.nan, np.nan

    d = df_1m.dropna(subset=["High", "Low", "Close", "Volume"]).copy()
    if d.empty:
        return np.nan, np.nan

    if d.index.tz is None:
        d.index = d.index.tz_localize("UTC").tz_convert(TIMEZONE_NY)
    else:
        d.index = d.index.tz_convert(TIMEZONE_NY)

    if closed_only and _is_ny_rth_open(now_ny):
        d = d[d.index < now_ny.floor("min")]

    if d.empty:
        return np.nan, np.nan

    rth_all = d[(d.index.time >= RTH_OPEN_ET) & (d.index.time < RTH_CLOSE_ET)]
    if rth_all.empty:
        return np.nan, np.nan

    latest_session_date = rth_all.index[-1].date()
    session_df = rth_all[rth_all.index.date == latest_session_date].copy()
    session_df = session_df[session_df["Volume"] > 0]
    if session_df.empty:
        return np.nan, np.nan

    vol = session_df["Volume"].astype(float)
    cum_vol = vol.sum()
    if not np.isfinite(cum_vol) or cum_vol <= 0:
        return np.nan, np.nan

    tp = (
        session_df["High"].astype(float)
        + session_df["Low"].astype(float)
        + session_df["Close"].astype(float)
    ) / 3.0

    vwap_val = float((tp * vol).sum() / cum_vol)
    last_close = float(session_df["Close"].iloc[-1])

    if not np.isfinite(vwap_val) or not np.isfinite(last_close):
        return np.nan, np.nan

    raw_above = bool(last_close > vwap_val)
    above_vwap = (not raw_above) if is_inverted else raw_above
    return vwap_val, above_vwap


def _extract_ticker_df(raw_data: pd.DataFrame, ticker: str, total_tickers: int) -> pd.DataFrame:
    if raw_data is None or raw_data.empty:
        return pd.DataFrame()
    if total_tickers == 1 and not isinstance(raw_data.columns, pd.MultiIndex):
        return raw_data.copy()
    if isinstance(raw_data.columns, pd.MultiIndex):
        if ticker in raw_data.columns.get_level_values(0):
            out = raw_data[ticker].copy()
            return out.droplevel(0, axis=1) if isinstance(out.columns, pd.MultiIndex) else out
        if ticker in raw_data.columns.get_level_values(-1):
            out = raw_data.xs(ticker, axis=1, level=-1).copy()
            return out.droplevel(-1, axis=1) if isinstance(out.columns, pd.MultiIndex) else out
    return pd.DataFrame()


def _normalize_tz(df: pd.DataFrame, tz=TIMEZONE_BRT) -> pd.DataFrame:
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(tz)
    else:
        df.index = df.index.tz_convert(tz)
    return df


@st.cache_data(ttl=25, show_spinner=False)
def fetch_and_process_data(
    tickers: Tuple[str, ...],
    rsi_len: int,
    ma_len: int,
    include_extended: bool,
    closed_only: bool,
) -> Dict[str, pd.DataFrame]:
    vwap_tickers = [t for t in tickers if t in VWAP_ELIGIBLE_TICKERS]
    try:
        raw_daily = yf.download(
            tickers=list(tickers), period="60d", interval="1d",
            group_by="ticker", threads=True, progress=False, auto_adjust=False,
        )
        raw_intraday_15m = yf.download(
            tickers=list(tickers), period="10d", interval="15m",
            group_by="ticker", prepost=include_extended, threads=True, progress=False, auto_adjust=False,
        )
        raw_intraday_30m = yf.download(
            tickers=list(tickers), period="10d", interval="30m",
            group_by="ticker", prepost=include_extended, threads=True, progress=False, auto_adjust=False,
        )
        raw_intraday_1m = (
            yf.download(
                tickers=vwap_tickers, period="2d", interval="1m",
                group_by="ticker", prepost=False, threads=True, progress=False, auto_adjust=False,
            )
            if vwap_tickers
            else pd.DataFrame()
        )
    except Exception as exc:
        raise RuntimeError("Falha ao baixar dados do Yahoo Finance") from exc

    processed: Dict[str, pd.DataFrame] = {}
    now_brt = pd.Timestamp.now(tz=TIMEZONE_BRT)
    now_ny = pd.Timestamp.now(tz=TIMEZONE_NY)

    for ticker in tickers:
        try:
            is_inverted = ticker in INVERTED_TICKERS
            sign = -1.0 if is_inverted else 1.0

            daily_change_pct = np.nan
            z_raw, z_ret, z_amp = np.nan, np.nan, np.nan
            df_d = _extract_ticker_df(raw_daily, ticker, len(tickers))
            if not df_d.empty and "Close" in df_d.columns:
                df_d = df_d.dropna(subset=["Close"]).copy()
                pct_live = df_d["Close"].pct_change() * 100.0
                if len(pct_live.dropna()) >= 1:
                    daily_change_pct = float(pct_live.dropna().iloc[-1])

                df_z = df_d
                if closed_only:
                    idx = df_d.index
                    if idx.tz is not None:
                        idx = idx.tz_convert(TIMEZONE_NY)
                    session_dates = idx.tz_localize(None).normalize()
                    today_ny = now_ny.tz_localize(None).normalize()
                    df_z = df_d[session_dates < today_ny]

                pct_z = df_z["Close"].pct_change() * 100.0
                z_raw = zscore_last(pct_z)
                z_ret = zscore_last(pct_z * sign)
                if {"High", "Low"}.issubset(df_z.columns):
                    z_amp = zscore_last(log_range_return(df_z["High"], df_z["Low"]), Z_WINDOW)

            above_ema8_30m = np.nan
            df_30m = _extract_ticker_df(raw_intraday_30m, ticker, len(tickers))
            if not df_30m.empty and "Close" in df_30m.columns:
                df_30m = df_30m.dropna(subset=["Close"]).copy()
                if not df_30m.empty:
                    df_30m = _normalize_tz(df_30m, TIMEZONE_BRT)
                    if closed_only:
                        df_30m = df_30m[df_30m.index < now_brt.floor("30min")]
                    if len(df_30m) >= EMA_30M_PERIOD:
                        ema8_30m = (
                            df_30m["Close"]
                            .ewm(span=EMA_30M_PERIOD, adjust=False, min_periods=EMA_30M_PERIOD)
                            .mean()
                            .iloc[-1]
                        )
                        last_close_30m = df_30m["Close"].iloc[-1]
                        if pd.notna(ema8_30m) and pd.notna(last_close_30m):
                            raw_above = bool(last_close_30m > ema8_30m)
                            above_ema8_30m = (not raw_above) if is_inverted else raw_above

            df_1m = _extract_ticker_df(raw_intraday_1m, ticker, len(vwap_tickers))
            vwap_rth, above_vwap_rth = calculate_rth_anchored_vwap(
                ticker, df_1m, now_ny=now_ny, closed_only=closed_only, is_inverted=is_inverted
            )

            df = _extract_ticker_df(raw_intraday_15m, ticker, len(tickers))
            if df.empty or "Close" not in df.columns:
                continue
            df = df.dropna(subset=["Close"]).copy()
            if df.empty:
                continue

            df = _normalize_tz(df, TIMEZONE_BRT)

            if closed_only:
                df = df[df.index < now_brt.floor("15min")]

            rsi = calculate_rsi_wilder(df["Close"], period=rsi_len)
            if sign < 0:
                rsi = 100.0 - rsi

            df["RSI"] = rsi
            df["RSI_MA"] = rsi.rolling(window=ma_len).mean()
            df = df.dropna(subset=["RSI", "RSI_MA"])
            if len(df) < 2:
                continue

            df["Spread"] = df["RSI"] - df["RSI_MA"]
            df["Acima_Media"] = df["RSI"] > df["RSI_MA"]
            df["Daily_Change_Pct"] = daily_change_pct
            df["Above_EMA8_30m"] = above_ema8_30m
            df["VWAP_RTH"] = vwap_rth
            df["Above_VWAP_RTH"] = above_vwap_rth
            df["Z_Raw_20d"] = z_raw
            df["Z_Score_20d"] = z_ret
            df["Z_Score_Amp_20d"] = z_amp
            processed[ticker] = df
        except Exception:
            continue

    if not processed:
        raise RuntimeError("Yahoo Finance retornou dados vazios")
    return processed


# ----------------------------------------------------------------------------
# Painel de resumo
# ----------------------------------------------------------------------------
SUMMARY_CSS = """
<style>
.vm-hero{border:1px solid rgba(255,255,255,.10);border-radius:14px;padding:16px 20px;
  background:linear-gradient(135deg,rgba(255,255,255,.04),rgba(255,255,255,.01));margin-bottom:12px}
.vm-hero-top{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px}
.vm-kicker{font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;opacity:.6}
.vm-verdict{font-size:1.7rem;font-weight:800;line-height:1.1}
.vm-score{font-size:2.2rem;font-weight:800;line-height:1}
.vm-score small{font-size:.9rem;font-weight:500;opacity:.6}
.vm-gauge{position:relative;height:12px;border-radius:8px;margin:14px 0 4px;
  background:linear-gradient(90deg,#ef4444 0%,#f59e0b 50%,#10b981 100%)}
.vm-marker{position:absolute;top:-5px;width:4px;height:22px;background:#fff;border-radius:2px;
  box-shadow:0 0 0 2px rgba(0,0,0,.45);transform:translateX(-50%)}
.vm-scale{display:flex;justify-content:space-between;font-size:.68rem;opacity:.5}
.vm-card{border:1px solid rgba(255,255,255,.10);border-radius:12px;padding:12px 14px;
  background:rgba(255,255,255,.025);height:100%}
.vm-card-title{font-size:.78rem;font-weight:600;opacity:.85}
.vm-card-sub{font-size:.66rem;opacity:.5;margin-bottom:6px}
.vm-pct{font-size:1.9rem;font-weight:800;line-height:1.1}
.vm-count{font-size:.75rem;opacity:.7;margin-left:6px;font-weight:500}
.vm-bar{display:flex;height:8px;border-radius:6px;overflow:hidden;margin:8px 0 4px;background:rgba(255,255,255,.08)}
.vm-legend{display:flex;justify-content:space-between;font-size:.68rem;opacity:.75}
</style>
"""


def _tone(pct: float) -> str:
    if pct is None or not np.isfinite(pct):
        return "#888888"
    if pct >= 60:
        return UP
    if pct <= 40:
        return DOWN
    return AMBER


def _verdict(score: float):
    if score >= 70:
        return "RISK-ON FORTE", UP
    if score >= 55:
        return "RISK-ON", UP
    if score > 45:
        return "NEUTRO / DIVIDIDO", AMBER
    if score > 30:
        return "RISK-OFF", DOWN
    return "RISK-OFF FORTE", DOWN


def _breadth_card(title: str, subtitle: str, up: int, down: int, up_lbl="Acima", down_lbl="Abaixo") -> str:
    total = up + down
    if total == 0:
        return (
            f'<div class="vm-card"><div class="vm-card-title">{title}</div>'
            f'<div class="vm-card-sub">{subtitle}</div><div class="vm-pct">–</div></div>'
        )
    pct = up / total * 100.0
    color = _tone(pct)
    return (
        f'<div class="vm-card"><div class="vm-card-title">{title}</div>'
        f'<div class="vm-card-sub">{subtitle}</div>'
        f'<div><span class="vm-pct" style="color:{color}">{pct:.0f}%</span>'
        f'<span class="vm-count">{up} de {total}</span></div>'
        f'<div class="vm-bar"><div style="width:{pct:.1f}%;background:{UP}"></div>'
        f'<div style="width:{100 - pct:.1f}%;background:{DOWN}"></div></div>'
        f'<div class="vm-legend"><span style="color:{UP}">▲ {up_lbl} {up}</span>'
        f'<span style="color:{DOWN}">▼ {down_lbl} {down}</span></div></div>'
    )


def render_summary_panel(
    acima_15m: int, total_15m: int,
    ema30_up: int, ema30_down: int,
    vwap_up: int, vwap_down: int,
    z_pos: int, z_neg: int,
    rss_value: float, rss_regime: str, rss_color: str,
    rss_eq_value: float, rss_eq_regime: str, rss_eq_color: str,
) -> None:
    st.markdown(SUMMARY_CSS, unsafe_allow_html=True)

    pcts = []
    if total_15m:
        pcts.append(acima_15m / total_15m * 100.0)
    if ema30_up + ema30_down:
        pcts.append(ema30_up / (ema30_up + ema30_down) * 100.0)
    if vwap_up + vwap_down:
        pcts.append(vwap_up / (vwap_up + vwap_down) * 100.0)
    if z_pos + z_neg:
        pcts.append(z_pos / (z_pos + z_neg) * 100.0)

    score = float(np.mean(pcts)) if pcts else 50.0
    verdict, vcolor = _verdict(score)
    now = datetime.now(TIMEZONE_BRT).strftime("%H:%M:%S")
    rss_txt = f"{rss_value:+.2f}" if np.isfinite(rss_value) else "–"
    rss_eq_txt = f"{rss_eq_value:+.2f}" if np.isfinite(rss_eq_value) else "–"

    hero = (
        '<div class="vm-hero"><div class="vm-hero-top">'
        '<div><div class="vm-kicker">Viés agregado do mercado</div>'
        f'<div class="vm-verdict" style="color:{vcolor}">{verdict}</div></div>'
        f'<div style="text-align:center"><div class="vm-kicker">RSS ponderado</div>'
        f'<div class="vm-score" style="color:{rss_color}">{rss_txt}'
        f'<small style="display:block;font-size:.72rem;letter-spacing:.05em">{rss_regime}</small></div></div>'
        f'<div style="text-align:center"><div class="vm-kicker">RSS sem ponderação</div>'
        f'<div class="vm-score" style="color:{rss_eq_color}">{rss_eq_txt}'
        f'<small style="display:block;font-size:.72rem;letter-spacing:.05em">{rss_eq_regime}</small></div></div>'
        f'<div style="text-align:right"><div class="vm-kicker">Placar · atualizado {now} BRT</div>'
        f'<div class="vm-score" style="color:{vcolor}">{score:.0f}<small> / 100</small></div></div></div>'
        f'<div class="vm-gauge"><div class="vm-marker" style="left:{score:.1f}%"></div></div>'
        '<div class="vm-scale"><span>Risk-off</span><span>Neutro</span><span>Risk-on</span></div></div>'
    )
    st.markdown(hero, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        _breadth_card("RSI vs Média · 15m", "RSI acima da sua média", acima_15m, total_15m - acima_15m),
        unsafe_allow_html=True,
    )
    c2.markdown(
        _breadth_card("Preço vs EMA 8 · 30m", "Fechamento acima da EMA", ema30_up, ema30_down),
        unsafe_allow_html=True,
    )
    c3.markdown(
        _breadth_card("Preço vs VWAP RTH · 1m", "Ancorada 09:30 ET (ETFs/ações)", vwap_up, vwap_down),
        unsafe_allow_html=True,
    )
    c4.markdown(
        _breadth_card("Z-Score retorno · 20d", "Ativos com z > 0 vs z < 0", z_pos, z_neg, "Positivos", "Negativos"),
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# Gráficos
# ----------------------------------------------------------------------------
def fmt_price(ticker: str, price: float) -> str:
    if pd.isna(price):
        return "-"
    if ticker.endswith("=X") or ticker == "DX-Y.NYB":
        return f"{price:.{3 if 'JPY' in ticker else 4}f}"
    if ticker.startswith("^"):
        return f"{price:,.2f}"
    return f"${price:.4f}" if price < 1 else f"${price:,.2f}"


def chart_title(ticker: str, df: pd.DataFrame) -> str:
    last = df.iloc[-1]
    above = bool(last["Acima_Media"])
    color = UP if above else DOWN
    status = "▲ ACIMA" if above else "▼ ABAIXO"
    z_amp = last["Z_Score_Amp_20d"]
    z_txt = f"{z_amp:+.1f}" if pd.notna(z_amp) else "–"
    return (
        f"<b>{label(ticker)}</b>  <span style=\"color:{color}\">{status}</span>"
        f" · RSI {last['RSI']:.0f} · ZAmp {z_txt}"
    )


def tick_config(x_labels: np.ndarray, n_ticks: int = 5):
    idx = np.unique(np.linspace(0, len(x_labels) - 1, n_ticks).round().astype(int))
    vals, texts, prev_day = [], [], None
    for i in idx:
        day, hm = x_labels[i].split(" ")
        texts.append(f"{day}<br>{hm}" if day != prev_day else hm)
        vals.append(x_labels[i])
        prev_day = day
    return vals, texts


def build_group_figure(tickers, data_map, candles: int, ncols: int) -> go.Figure:
    n = len(tickers)
    nrows = int(np.ceil(n / ncols))
    v_spacing = 0.12 if nrows == 1 else min(0.08, 0.7 / (nrows - 1))
    fig = make_subplots(
        rows=nrows, cols=ncols,
        subplot_titles=[chart_title(t, data_map[t]) for t in tickers],
        vertical_spacing=v_spacing, horizontal_spacing=0.05,
    )

    for idx, ticker in enumerate(tickers):
        row, col = idx // ncols + 1, idx % ncols + 1
        d = data_map[ticker].tail(candles)
        x = np.array(d.index.strftime("%d/%m %H:%M"))
        rsi, ma = d["RSI"].to_numpy(), d["RSI_MA"].to_numpy()
        above = rsi > ma
        color = UP if above[-1] else DOWN

        fig.add_hrect(y0=70, y1=100, fillcolor="rgba(239,68,68,0.07)", line_width=0, layer="below", row=row, col=col)
        fig.add_hrect(y0=0, y1=30, fillcolor="rgba(16,185,129,0.07)", line_width=0, layer="below", row=row, col=col)
        for lvl, dash in ((70, "dash"), (30, "dash"), (50, "dot")):
            fig.add_hline(y=lvl, line_dash=dash, line_width=1, line_color="rgba(255,255,255,0.18)", row=row, col=col)

        fig.add_trace(go.Scatter(
            x=x, y=ma, mode="lines", name="SMA",
            line=dict(color=AMBER, width=1.4, dash="dot"),
            hovertemplate="SMA %{y:.1f}<extra></extra>"), row=row, col=col)
        fig.add_trace(go.Scatter(
            x=x, y=np.where(above, rsi, ma), mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(16,185,129,0.28)", hoverinfo="skip"), row=row, col=col)
        fig.add_trace(go.Scatter(
            x=x, y=ma, mode="lines", line=dict(width=0), hoverinfo="skip"), row=row, col=col)
        fig.add_trace(go.Scatter(
            x=x, y=np.where(above, ma, rsi), mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(239,68,68,0.28)", hoverinfo="skip"), row=row, col=col)

        for state, seg_color in ((True, UP), (False, DOWN)):
            seg = above[1:] == state
            k = int(seg.sum())
            if k == 0:
                continue
            xs = np.empty(3 * k, dtype=object)
            ys = np.full(3 * k, np.nan)
            xs[0::3], xs[1::3], xs[2::3] = x[:-1][seg], x[1:][seg], x[1:][seg]
            ys[0::3], ys[1::3] = rsi[:-1][seg], rsi[1:][seg]
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines", connectgaps=False,
                line=dict(color=seg_color, width=2), hoverinfo="skip"), row=row, col=col)

        fig.add_trace(go.Scatter(
            x=x, y=rsi, mode="markers", name="RSI",
            marker=dict(size=1, opacity=0),
            hovertemplate="RSI %{y:.1f}<extra></extra>"), row=row, col=col)

        fig.add_trace(go.Scatter(
            x=[x[-1]], y=[rsi[-1]], mode="markers", hoverinfo="skip",
            marker=dict(size=8, color=color, line=dict(color="#fff", width=1.2))), row=row, col=col)

        vals, texts = tick_config(x)
        fig.update_xaxes(
            type="category", categoryorder="array", categoryarray=list(x),
            tickmode="array", tickvals=vals, ticktext=texts,
            tickfont=dict(size=10), showgrid=False, row=row, col=col)
        fig.update_yaxes(
            range=[0, 100], tickvals=[30, 50, 70], tickfont=dict(size=10),
            gridcolor="rgba(255,255,255,0.05)", zeroline=False, row=row, col=col)

    fig.update_layout(
        height=275 * nrows,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.02)",
        margin=dict(l=10, r=10, t=45, b=10),
        hovermode="x unified",
        showlegend=False,
        font=dict(size=11),
    )
    fig.update_annotations(font_size=12)
    return fig


# ----------------------------------------------------------------------------
# Black-Scholes-Merton: Delta, Gamma, Vanna, Charm, DEX, GEX e IV (Brent + Bisseção)
# ----------------------------------------------------------------------------
def time_to_expiry_years(expiry_str: str, now_utc: datetime) -> float:
    expiry_dt = datetime.strptime(expiry_str, "%Y-%m-%d").replace(
        hour=21, minute=0, second=0, tzinfo=timezone.utc
    )
    seconds_remaining = max((expiry_dt - now_utc).total_seconds(), 0.0)
    return seconds_remaining / (365.0 * 24.0 * 3600.0)


def bs_d1_d2(
    S: np.ndarray, K: np.ndarray, T: np.ndarray, r: float, q: float, sigma: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    vol_sqrt_t = np.maximum(sigma * np.sqrt(np.maximum(T, 0.0)), 1e-12)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_t
    d2 = d1 - sigma * np.sqrt(np.maximum(T, 0.0))
    return d1, d2


def bs_price_scalar(
    S: float, K: float, T: float, r: float, q: float, sigma: float, option_type: str
) -> float:
    if T <= 0 or sigma <= 0:
        return max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)
    d1_val, d2_val = bs_d1_d2(
        np.array([S], dtype=float),
        np.array([K], dtype=float),
        np.array([T], dtype=float),
        r,
        q,
        np.array([sigma], dtype=float),
    )
    d1_f, d2_f = float(d1_val[0]), float(d2_val[0])
    if option_type == "call":
        return float(S * np.exp(-q * T) * norm.cdf(d1_f) - K * np.exp(-r * T) * norm.cdf(d2_f))
    return float(K * np.exp(-r * T) * norm.cdf(-d2_f) - S * np.exp(-q * T) * norm.cdf(-d1_f))


def _bs_price_vec(S: np.ndarray, K: np.ndarray, T: np.ndarray, r: float, q: float, sig: np.ndarray, is_call: np.ndarray) -> np.ndarray:
    sq = np.sqrt(np.maximum(T, 1e-12))
    d1, d2 = bs_d1_d2(S, K, T, r, q, sig)
    disc_q = np.exp(-q * T)
    disc_r = np.exp(-r * T)
    call_px = S * disc_q * norm.cdf(d1) - K * disc_r * norm.cdf(d2)
    put_px = K * disc_r * norm.cdf(-d2) - S * disc_q * norm.cdf(-d1)
    return np.where(is_call, call_px, put_px)


def _iv_from_price_vec(S: np.ndarray, K: np.ndarray, T: np.ndarray, r: float, q: float, px: np.ndarray, is_call: np.ndarray) -> np.ndarray:
    """Bisseção vetorizada (inspirada no arquivo de referência) para recuperar IV quando o Yahoo devolve IV zerada."""
    lo = np.full(len(K), 0.01, dtype=float)
    hi = np.full(len(K), 3.0, dtype=float)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        up = _bs_price_vec(S, K, T, r, q, mid, is_call) < px
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    low_px = _bs_price_vec(S, K, T, r, q, np.full(len(K), 0.01, dtype=float), is_call)
    high_px = _bs_price_vec(S, K, T, r, q, np.full(len(K), 3.0, dtype=float), is_call)
    ok = np.isfinite(px) & (px > low_px + 1e-6) & (px < high_px)
    return np.where(ok, 0.5 * (lo + hi), np.nan)


def solve_iv_from_mid(
    mid_price: float, S: float, K: float, T: float, r: float, q: float, option_type: str
) -> float:
    if not np.isfinite(mid_price) or mid_price <= 0 or T <= 0 or S <= 0 or K <= 0:
        return np.nan
    intrinsic = (
        max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
        if option_type == "call"
        else max(K * np.exp(-r * T) - S * np.exp(-q * T), 0.0)
    )
    if mid_price <= intrinsic + 1e-6:
        return np.nan
    try:
        return float(
            brentq(
                lambda vol: bs_price_scalar(S, K, T, r, q, vol, option_type) - mid_price,
                1e-4,
                5.0,
                xtol=1e-6,
                maxiter=100,
            )
        )
    except ValueError:
        return np.nan


def bs_greeks(
    S: np.ndarray, K: np.ndarray, T: np.ndarray, r: float, q: float, sigma: np.ndarray, option_type: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Retorna Delta, Gamma, Vanna e Charm vetorizados segundo Black-Scholes-Merton."""
    safe_t = np.maximum(T, 1e-6)
    sq = np.sqrt(safe_t)
    d1, d2 = bs_d1_d2(S, K, safe_t, r, q, sigma)
    disc_q = np.exp(-q * safe_t)
    pdf_d1 = norm.pdf(d1)

    call_delta = disc_q * norm.cdf(d1)
    put_delta = disc_q * (norm.cdf(d1) - 1.0)
    delta = np.where(option_type == "call", call_delta, put_delta)

    safe_denom = np.maximum(S * sigma * sq, 1e-12)
    gamma = (disc_q * pdf_d1) / safe_denom

    # Vanna (dDelta/dVol por 1 ponto de vol = 0.01) e Charm (dDelta/dt por dia)
    vanna = -disc_q * pdf_d1 * (d2 / np.maximum(sigma, 1e-6)) * 0.01
    charm = (
        -disc_q
        * (
            pdf_d1 * (2.0 * (r - q) * safe_t - d2 * sigma * sq) / np.maximum(2.0 * safe_t * sigma * sq, 1e-12)
            - q * np.where(option_type == "call", norm.cdf(d1), -norm.cdf(-d1))
        )
        / 365.0
    )
    return delta, gamma, vanna, charm


def bs_gamma(spot: float, strike: np.ndarray, iv: np.ndarray, t: float, r: float, q: float) -> np.ndarray:
    sqrt_t = np.sqrt(t)
    d1 = (np.log(spot / strike) + (r - q + 0.5 * iv**2) * t) / (iv * sqrt_t)
    pdf = np.exp(-0.5 * d1**2) / np.sqrt(2.0 * np.pi)
    return np.exp(-q * t) * pdf / (spot * iv * sqrt_t)


def compute_chain_exposures(
    symbol: str,
    spot: float,
    expirations: List[str],
    chains_by_exp: Dict[str, Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]],
    now_utc: datetime,
    r: float = 0.045,
    q: float = 0.012,
) -> pd.DataFrame:
    rows = []
    for exp in expirations:
        T = time_to_expiry_years(exp, now_utc)
        if T <= 0:
            continue
        calls, puts = chains_by_exp.get(exp, (None, None))
        for side, df_side in (("call", calls), ("put", puts)):
            if df_side is None or df_side.empty:
                continue
            temp = df_side.copy()
            temp["ticker"] = symbol
            temp["spot"] = float(spot)
            temp["expiry"] = exp
            temp["T"] = T
            temp["option_type"] = side
            rows.append(temp)

    if not rows:
        return pd.DataFrame()

    df = pd.concat(rows, ignore_index=True)

    for col in ("strike", "lastPrice", "bid", "ask", "volume", "openInterest", "impliedVolatility"):
        df[col] = pd.to_numeric(df.get(col), errors="coerce")

    df = df[(df["strike"] > 0) & (df["openInterest"].fillna(0) > 0)].copy()
    if df.empty:
        return pd.DataFrame()

    valid_ba = (df["bid"] > 0) & (df["ask"] >= df["bid"])
    df["mid_price"] = np.where(valid_ba, 0.5 * (df["bid"] + df["ask"]), df["lastPrice"])

    iv = df["impliedVolatility"].copy()
    missing_iv_mask = iv.isna() | (iv <= 1e-4)
    if missing_iv_mask.any():
        sub_m = df[missing_iv_mask]
        est_vec = _iv_from_price_vec(
            S=sub_m["spot"].to_numpy(dtype=float),
            K=sub_m["strike"].to_numpy(dtype=float),
            T=sub_m["T"].to_numpy(dtype=float),
            r=r,
            q=q,
            px=sub_m["mid_price"].to_numpy(dtype=float),
            is_call=(sub_m["option_type"].to_numpy(dtype=str) == "call"),
        )
        iv.loc[missing_iv_mask] = est_vec

        still_missing = iv.isna() | (iv <= 1e-4)
        if still_missing.any():
            for idx in df[still_missing].index:
                row = df.loc[idx]
                iv.loc[idx] = solve_iv_from_mid(
                    float(row["mid_price"]),
                    float(row["spot"]),
                    float(row["strike"]),
                    float(row["T"]),
                    r,
                    q,
                    str(row["option_type"]),
                )

    df["iv_used"] = iv
    df = df[df["iv_used"].notna() & (df["iv_used"] > 1e-4) & (df["iv_used"] <= 5.0)].copy()
    if df.empty:
        return pd.DataFrame()

    delta, gamma, vanna, charm = bs_greeks(
        S=df["spot"].to_numpy(dtype=float),
        K=df["strike"].to_numpy(dtype=float),
        T=df["T"].to_numpy(dtype=float),
        r=r,
        q=q,
        sigma=df["iv_used"].to_numpy(dtype=float),
        option_type=df["option_type"].to_numpy(dtype=str),
    )

    df["delta"] = delta
    df["gamma"] = gamma
    df["vanna"] = vanna
    df["charm"] = charm

    sign_gex = np.where(df["option_type"] == "call", 1.0, -1.0)
    df["dex_shares"] = df["delta"] * df["openInterest"] * CONTRACT_MULTIPLIER
    df["dex_notional_usd"] = df["dex_shares"] * df["spot"]
    df["gex_notional_usd"] = (
        sign_gex * df["gamma"] * df["openInterest"] * CONTRACT_MULTIPLIER * (df["spot"] ** 2) * 0.01
    )
    df["vex_notional_usd"] = (
        sign_gex * df["vanna"] * df["openInterest"] * CONTRACT_MULTIPLIER * df["spot"]
    )
    df["charm_notional_usd"] = (
        sign_gex * df["charm"] * df["openInterest"] * CONTRACT_MULTIPLIER * df["spot"]
    )
    df["prem_est_usd"] = df["volume"].fillna(0.0) * df["mid_price"].fillna(0.0) * CONTRACT_MULTIPLIER

    return df[
        [
            "ticker",
            "expiry",
            "T",
            "option_type",
            "strike",
            "spot",
            "bid",
            "ask",
            "mid_price",
            "lastPrice",
            "volume",
            "openInterest",
            "impliedVolatility",
            "iv_used",
            "delta",
            "gamma",
            "vanna",
            "charm",
            "dex_shares",
            "dex_notional_usd",
            "gex_notional_usd",
            "vex_notional_usd",
            "charm_notional_usd",
            "prem_est_usd",
        ]
    ]


def compute_chain_surface_metrics(cdf: pd.DataFrame, spot: float) -> Dict[str, object]:
    """Extrai métricas de superfície e fluxo (inspiradas no arquivo de referência):
    IV ATM, Skew 25Δ, Risk Reversal 25Δ, Put/Call OI, Put/Call Volume, Prêmio C/P e Term Structure.
    """
    if cdf is None or cdf.empty:
        return {}

    calls = cdf[cdf["option_type"] == "call"]
    puts = cdf[cdf["option_type"] == "put"]

    oi_c = float(calls["openInterest"].sum()) if not calls.empty else 0.0
    oi_p = float(puts["openInterest"].sum()) if not puts.empty else 0.0
    vol_c = float(calls["volume"].fillna(0).sum()) if not calls.empty else 0.0
    vol_p = float(puts["volume"].fillna(0).sum()) if not puts.empty else 0.0
    prem_c = float(calls["prem_est_usd"].fillna(0).sum()) if not calls.empty else 0.0
    prem_p = float(puts["prem_est_usd"].fillna(0).sum()) if not puts.empty else 0.0

    exps = sorted(cdf["expiry"].unique().tolist())
    term_rows: List[Tuple[str, float]] = []
    iv_atm = np.nan

    for idx_e, exp_str in enumerate(exps):
        sub_e = cdf[cdf["expiry"] == exp_str]
        if sub_e.empty:
            continue
        nearest_k = sub_e.iloc[(sub_e["strike"] - spot).abs().argsort()[:1]]["strike"].iloc[0]
        atm_iv = float(sub_e[sub_e["strike"] == nearest_k]["iv_used"].mean())
        if np.isfinite(atm_iv):
            term_rows.append((exp_str, atm_iv))
            if idx_e == 0:
                iv_atm = atm_iv

    skew_25d = np.nan
    rr_25d = np.nan
    ref_exp = exps[1] if len(exps) > 1 else (exps[0] if exps else None)
    if ref_exp:
        sub_ref = cdf[cdf["expiry"] == ref_exp]
        c_ref = sub_ref[sub_ref["option_type"] == "call"]
        p_ref = sub_ref[sub_ref["option_type"] == "put"]
        if not c_ref.empty and not p_ref.empty:
            c25_iv = float(c_ref.iloc[(c_ref["delta"] - 0.25).abs().argsort()[:1]]["iv_used"].iloc[0])
            p25_iv = float(p_ref.iloc[(p_ref["delta"] - (-0.25)).abs().argsort()[:1]]["iv_used"].iloc[0])
            if np.isfinite(c25_iv) and np.isfinite(p25_iv):
                skew_25d = p25_iv - c25_iv
                rr_25d = c25_iv - p25_iv

    return {
        "iv_atm": iv_atm,
        "skew_25d": skew_25d,
        "rr_25d": rr_25d,
        "pc_oi": (oi_p / oi_c) if oi_c > 0 else np.nan,
        "pc_vol": (vol_p / vol_c) if vol_c > 0 else np.nan,
        "prem_c": prem_c,
        "prem_p": prem_p,
        "term_structure": term_rows[:5],
    }


# ----------------------------------------------------------------------------
# GEX 0DTE (Yahoo Finance + Black-Scholes)
# ----------------------------------------------------------------------------
DEFAULT_GEX_ASSETS: Dict[str, Dict[str, object]] = {
    "SPX": {"yf": "^SPX", "roots": {"SPXW"}},
    "SPY": {"yf": "SPY", "roots": {"SPY"}},
    "NDX": {"yf": "^NDX", "roots": {"NDXP"}},
    "QQQ": {"yf": "QQQ", "roots": {"QQQ"}},
}
GEX_CONTRACT_MULTIPLIER = 100
GEX_RISK_FREE = 0.04
GEX_DIV_YIELD = 0.0
GEX_MIN_T_MINUTES = 15
GEX_MIN_IV = 0.01
GEX_HISTORY_BUCKET_MIN = 5
GEX_HISTORY_FILE = Path(__file__).with_name("gex_0dte_historico.csv")
GEX_HISTORY_COLS = ["Data_NY", "Bucket_NY", "Ativo", "Spot", "Call_GEX", "Put_GEX", "Net_GEX", "Contratos"]


def _init_gex_state() -> None:
    if "gex_assets_config" not in st.session_state:
        st.session_state["gex_assets_config"] = {
            k: {"yf": v["yf"], "roots": set(v["roots"])}
            for k, v in DEFAULT_GEX_ASSETS.items()
        }
    if "gex_active_order" not in st.session_state:
        st.session_state["gex_active_order"] = list(DEFAULT_GEX_ASSETS.keys())


def _get_active_gex_assets() -> Dict[str, Dict[str, object]]:
    _init_gex_state()
    cfg: Dict[str, Dict[str, object]] = st.session_state["gex_assets_config"]
    order: List[str] = st.session_state["gex_active_order"]
    return {a: cfg[a] for a in order if a in cfg}


def _parse_new_gex_asset(raw_input: str) -> Tuple[str, str, Optional[Set[str]]]:
    cleaned = raw_input.strip().upper()
    if not cleaned:
        raise ValueError("Informe um ticker válido.")

    custom_root: Optional[Set[str]] = None
    if ":" in cleaned:
        sym_part, root_part = cleaned.split(":", 1)
        sym_part = sym_part.strip()
        root_part = root_part.strip()
        if root_part:
            custom_root = {r.strip() for r in root_part.split(",") if r.strip()}
    else:
        sym_part = cleaned

    if not sym_part:
        raise ValueError("Ticker vazio.")

    reverse_labels = {v.upper(): k for k, v in LABELS.items()}
    yf_ticker = reverse_labels.get(sym_part, sym_part)
    ativo_key = yf_ticker.lstrip("^") if yf_ticker.startswith("^") else yf_ticker
    if ativo_key in DEFAULT_GEX_ASSETS and yf_ticker != DEFAULT_GEX_ASSETS[ativo_key]["yf"]:
        ativo_key = yf_ticker

    return ativo_key, yf_ticker, custom_root


def _empty_profile() -> pd.DataFrame:
    return pd.DataFrame(columns=["Strike", "Call_GEX", "Put_GEX", "Net_GEX"])


def compute_gex_0dte(
    ativo: str,
    yf_symbol: str,
    roots: Optional[Set[str]],
    spot: float,
    calls: Optional[pd.DataFrame],
    puts: Optional[pd.DataFrame],
    today_occ: str,
    now_ny: pd.Timestamp,
) -> Dict[str, object]:
    cols = ["contractSymbol", "strike", "lastPrice", "volume", "openInterest", "impliedVolatility"]
    frames = []
    for tipo, df in (("C", calls), ("P", puts)):
        if df is not None and not df.empty:
            d0 = df.reindex(columns=cols).copy()
            d0["tipo"] = tipo
            frames.append(d0)
    d = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols + ["tipo"])

    if not d.empty:
        sym = d["contractSymbol"].astype(str)
        exp_mask = sym.str[-15:-9] == today_occ
        if roots:
            d = d[exp_mask & sym.str[:-15].isin(roots)].copy()
        else:
            d = d[exp_mask].copy()

    for c in ("strike", "lastPrice", "volume", "openInterest", "impliedVolatility"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["strike"])
    d[["lastPrice", "volume", "openInterest", "impliedVolatility"]] = d[["lastPrice", "volume", "openInterest", "impliedVolatility"]].fillna(0.0)

    close = now_ny.normalize() + pd.Timedelta(hours=16)
    secs = max((close - now_ny).total_seconds(), GEX_MIN_T_MINUTES * 60.0)
    t_yr = secs / (365.0 * 24.0 * 3600.0)

    if not d.empty:
        miss_iv = d["impliedVolatility"] < GEX_MIN_IV
        if miss_iv.any():
            sub_m = d[miss_iv]
            est_iv = _iv_from_price_vec(
                S=np.full(len(sub_m), float(spot), dtype=float),
                K=sub_m["strike"].to_numpy(dtype=float),
                T=np.full(len(sub_m), float(t_yr), dtype=float),
                r=GEX_RISK_FREE,
                q=GEX_DIV_YIELD,
                px=sub_m["lastPrice"].to_numpy(dtype=float),
                is_call=(sub_m["tipo"].to_numpy(dtype=str) == "C"),
            )
            valid_est = np.isfinite(est_iv) & (est_iv >= GEX_MIN_IV) & (est_iv <= 3.0)
            updated_iv = d["impliedVolatility"].to_numpy(dtype=float).copy()
            idx_pos = np.flatnonzero(miss_iv.to_numpy())
            updated_iv[idx_pos[valid_est]] = est_iv[valid_est]
            d["impliedVolatility"] = updated_iv

    d = d[
        (d["strike"] > 0) & (d["volume"] > 0) & (d["openInterest"] > 0) & (d["impliedVolatility"] >= GEX_MIN_IV)
    ].copy()

    call_gex = put_gex = 0.0
    profile = _empty_profile()
    call_wall = put_wall = None
    call_wall_gex = put_wall_gex = None
    if not d.empty:
        gamma = bs_gamma(
            spot, d["strike"].to_numpy(float), d["impliedVolatility"].to_numpy(float),
            t_yr, GEX_RISK_FREE, GEX_DIV_YIELD,
        )
        gex = gamma * d["openInterest"].to_numpy(float) * d["volume"].to_numpy(float) \
            * GEX_CONTRACT_MULTIPLIER * spot**2 * 0.01
        d["signed"] = np.where(d["tipo"] == "C", gex, -gex)
        d = d[np.isfinite(d["signed"])]

        call_gex = float(d.loc[d["tipo"] == "C", "signed"].sum())
        put_gex = float(d.loc[d["tipo"] == "P", "signed"].sum())
        piv = d.pivot_table(index="strike", columns="tipo", values="signed", aggfunc="sum", fill_value=0.0)
        piv = piv.reindex(columns=["C", "P"], fill_value=0.0).sort_index()
        profile = pd.DataFrame({
            "Strike": piv.index.to_numpy(float),
            "Call_GEX": piv["C"].to_numpy(float),
            "Put_GEX": piv["P"].to_numpy(float),
        })
        profile["Net_GEX"] = profile["Call_GEX"] + profile["Put_GEX"]
        if profile["Call_GEX"].max() > 0:
            idx_cw = profile["Call_GEX"].idxmax()
            call_wall = float(profile.loc[idx_cw, "Strike"])
            call_wall_gex = float(profile.loc[idx_cw, "Call_GEX"])
        if profile["Put_GEX"].min() < 0:
            idx_pw = profile["Put_GEX"].idxmin()
            put_wall = float(profile.loc[idx_pw, "Strike"])
            put_wall_gex = float(profile.loc[idx_pw, "Put_GEX"])

    return {
        "Ativo": ativo,
        "YF_Ticker": yf_symbol,
        "Spot": float(spot),
        "Call_GEX": call_gex,
        "Put_GEX": put_gex,
        "Net_GEX": call_gex + put_gex,
        "Call_Wall": call_wall,
        "Call_Wall_GEX": call_wall_gex,
        "Put_Wall": put_wall,
        "Put_Wall_GEX": put_wall_gex,
        "Contratos": int(len(d)),
        "Data_NY": today_occ,
        "Perfil": profile,
    }


def _yf_spot(tk: "yf.Ticker") -> float:
    fast_info = getattr(tk, "fast_info", None)
    if fast_info:
        for attr in ("last_price", "regular_market_price"):
            try:
                val = fast_info.get(attr) if hasattr(fast_info, "get") else getattr(fast_info, attr, None)
            except Exception:
                val = None
            if val is not None and np.isfinite(val) and float(val) > 0:
                return float(val)

    info = getattr(tk, "info", None) or {}
    for key in ("currentPrice", "regularMarketPrice", "postMarketPrice", "preMarketPrice"):
        val = info.get(key)
        if val is not None and np.isfinite(val) and float(val) > 0:
            return float(val)

    hist = tk.history(period="1d", interval="1m")
    return float(hist["Close"].dropna().iloc[-1])


def _fetch_gex_one(
    ativo: str, cfg: Dict[str, object], now_ny: pd.Timestamp, now_utc: datetime
) -> Dict[str, object]:
    today_iso, today_occ = now_ny.strftime("%Y-%m-%d"), now_ny.strftime("%y%m%d")
    yf_sym = str(cfg["yf"])
    roots = cfg.get("roots")
    roots_set: Optional[Set[str]] = set(roots) if isinstance(roots, (set, list, tuple)) and len(roots) > 0 else None

    tk = yf.Ticker(yf_sym)
    spot = _yf_spot(tk)
    expirations = list(tk.options or ())
    chains_by_exp: Dict[str, Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]] = {}
    for exp in expirations:
        try:
            ch = tk.option_chain(exp)
            chains_by_exp[exp] = (ch.calls, ch.puts)
        except Exception:
            chains_by_exp[exp] = (None, None)

    calls_0dte, puts_0dte = chains_by_exp.get(today_iso, (None, None))
    gex_row = compute_gex_0dte(ativo, yf_sym, roots_set, spot, calls_0dte, puts_0dte, today_occ, now_ny)
    chain_exp_df = compute_chain_exposures(
        symbol=ativo,
        spot=spot,
        expirations=expirations,
        chains_by_exp=chains_by_exp,
        now_utc=now_utc,
    )
    gex_row["Chain_Exposures"] = chain_exp_df
    gex_row["Surface_Metrics"] = compute_chain_surface_metrics(chain_exp_df, spot)
    return gex_row


def _load_gex_history() -> pd.DataFrame:
    try:
        df = pd.read_csv(GEX_HISTORY_FILE, dtype={"Data_NY": str, "Bucket_NY": str, "Ativo": str})
        return df.reindex(columns=GEX_HISTORY_COLS)
    except Exception:
        return pd.DataFrame(columns=GEX_HISTORY_COLS)


@st.cache_resource(show_spinner=False)
def _gex_history_store() -> Dict[str, object]:
    return {"lock": threading.Lock(), "df": _load_gex_history()}


def record_gex_snapshot(rows: List[Dict[str, object]], now_ny: pd.Timestamp) -> None:
    if not _is_ny_rth_open(now_ny):
        return
    today = now_ny.strftime("%y%m%d")
    bucket = now_ny.floor(f"{GEX_HISTORY_BUCKET_MIN}min").strftime("%H:%M")
    store = _gex_history_store()
    with store["lock"]:
        df = store["df"]
        for r in rows:
            if int(r["Contratos"]) == 0:
                continue
            new = {
                "Data_NY": today, "Bucket_NY": bucket, "Ativo": r["Ativo"], "Spot": r["Spot"],
                "Call_GEX": r["Call_GEX"], "Put_GEX": r["Put_GEX"], "Net_GEX": r["Net_GEX"],
                "Contratos": r["Contratos"],
            }
            mask = (df["Data_NY"] == today) & (df["Bucket_NY"] == bucket) & (df["Ativo"] == r["Ativo"])
            if mask.any():
                for k, v in new.items():
                    df.loc[mask, k] = v
            else:
                df = pd.concat([df, pd.DataFrame([new])], ignore_index=True)
        keep_days = sorted(df["Data_NY"].dropna().unique())[-10:]
        df = df[df["Data_NY"].isin(keep_days)].reset_index(drop=True)
        store["df"] = df
        try:
            df.to_csv(GEX_HISTORY_FILE, index=False)
        except OSError:
            pass


def gex_history_today(ativo: str, today_occ: str) -> pd.DataFrame:
    store = _gex_history_store()
    with store["lock"]:
        df = store["df"]
        d = df[(df["Data_NY"] == today_occ) & (df["Ativo"] == ativo)].sort_values("Bucket_NY").copy()
    d["Net_GEX"] = pd.to_numeric(d["Net_GEX"], errors="coerce")
    d["Cum_Dia"] = d["Net_GEX"].cumsum()
    return d


@st.cache_data(ttl=60, show_spinner=False)
def fetch_gex_0dte(assets_tuple: Tuple[Tuple[str, str, Tuple[str, ...]], ...]) -> Tuple[List[Dict[str, object]], Dict[str, str]]:
    now_ny = pd.Timestamp.now(tz=TIMEZONE_NY)
    now_utc = datetime.now(timezone.utc)
    active_map = {
        ativo: {"yf": yf_sym, "roots": set(roots)}
        for ativo, yf_sym, roots in assets_tuple
    }
    rows: List[Dict[str, object]] = []
    errors: Dict[str, str] = {}
    if not active_map:
        return rows, errors

    with ThreadPoolExecutor(max_workers=len(active_map)) as pool:
        futures = {a: pool.submit(_fetch_gex_one, a, cfg, now_ny, now_utc) for a, cfg in active_map.items()}
        for ativo, fut in futures.items():
            try:
                rows.append(fut.result())
            except Exception as exc:
                errors[ativo] = f"{type(exc).__name__}: {str(exc)[:100]}"
    try:
        record_gex_snapshot(rows, now_ny)
    except Exception:
        pass
    return rows, errors


def _fmt_gex(v: float) -> str:
    if v is None or not np.isfinite(v):
        return "–"
    sign = "-" if v < 0 else ""
    a = abs(v)
    for div, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= div:
            return f"{sign}${a / div:.2f}{suffix}"
    return f"{sign}${a:,.0f}"


def _fmt_gex_exact(v: Optional[float]) -> str:
    if v is None or not np.isfinite(v):
        return "–"
    sign = "-" if v < 0 else "+" if v > 0 else ""
    return f"{sign}${abs(v):,.2f}"


def _fmt_strike(v: Optional[float]) -> str:
    if v is None or not np.isfinite(v):
        return "–"
    return f"{v:,.2f}".rstrip("0").rstrip(".")


def _gex_card(
    ativo: str, row: Optional[Dict[str, object]], err: Optional[str], cum_day: Optional[float] = None
) -> str:
    head = f'<div class="vm-card"><div class="vm-card-title">{ativo} · 0DTE</div>'
    if row is None:
        return (
            head + '<div class="vm-card-sub">Indisponível agora</div>'
            '<div class="vm-pct" style="color:#888888">–</div>'
            f'<div class="vm-legend"><span>{html.escape(err or "sem resposta")}</span></div></div>'
        )
    if int(row["Contratos"]) == 0:
        return (
            head + '<div class="vm-card-sub">Sem opções 0DTE com IV, OI e volume hoje</div>'
            '<div class="vm-pct" style="color:#888888">–</div></div>'
        )

    call, put, net = float(row["Call_GEX"]), float(row["Put_GEX"]), float(row["Net_GEX"])
    total = call + abs(put)
    pct_call = call / total * 100.0 if total > 0 else 50.0
    if net > 0:
        color, badge = UP, "GAMMA POSITIVO"
    elif net < 0:
        color, badge = DOWN, "GAMMA NEGATIVO"
    else:
        color, badge = AMBER, "NEUTRO"

    if cum_day is not None and np.isfinite(cum_day):
        cum_color = UP if cum_day > 0 else DOWN if cum_day < 0 else "#888888"
        cum_txt = _fmt_gex(cum_day)
    else:
        cum_color, cum_txt = "#888888", "coletando…"

    cw_strike = _fmt_strike(row.get("Call_Wall"))
    cw_val = _fmt_gex_exact(row.get("Call_Wall_GEX"))
    pw_strike = _fmt_strike(row.get("Put_Wall"))
    pw_val = _fmt_gex_exact(row.get("Put_Wall_GEX"))

    return (
        head
        + f'<div class="vm-card-sub">Spot {float(row["Spot"]):,.2f} · {int(row["Contratos"])} contratos</div>'
        f'<div><span class="vm-pct" style="color:{color}">{_fmt_gex(net)}</span>'
        f'<span class="vm-count">{badge}</span></div>'
        f'<div class="vm-bar"><div style="width:{pct_call:.1f}%;background:{UP}"></div>'
        f'<div style="width:{100 - pct_call:.1f}%;background:{DOWN}"></div></div>'
        f'<div class="vm-legend"><span style="color:{UP}">▲ Call {_fmt_gex(call)}</span>'
        f'<span style="color:{DOWN}">▼ Put {_fmt_gex(put)}</span></div>'
        f'<div class="vm-legend" style="margin-top:6px;opacity:1">'
        f'<span style="color:#00e600">Call Wall: {cw_strike}</span>'
        f'<span style="color:#00e600">{cw_val}</span></div>'
        f'<div class="vm-legend" style="margin-top:3px;opacity:1">'
        f'<span style="color:#d9261c">Put Wall: {pw_strike}</span>'
        f'<span style="color:#d9261c">{pw_val}</span></div>'
        f'<div class="vm-legend" style="margin-top:6px;opacity:1">'
        f'<span>Acumulado do dia</span><span style="color:{cum_color}">{cum_txt}</span></div></div>'
    )


def build_gex_profile_figure(ativo: str, row: Dict[str, object], window_pct: float) -> go.Figure:
    prof: pd.DataFrame = row["Perfil"].sort_values("Strike", ascending=False).copy()
    spot = float(row["Spot"])
    call_wall = row.get("Call_Wall")
    call_wall_gex = row.get("Call_Wall_GEX")
    put_wall = row.get("Put_Wall")
    put_wall_gex = row.get("Put_Wall_GEX")

    lo, hi = spot * (1 - window_pct / 100.0), spot * (1 + window_pct / 100.0)
    for wall in (call_wall, put_wall):
        if wall is not None:
            lo, hi = min(lo, wall), max(hi, wall)
    pad = (hi - lo) * 0.03
    lo, hi = lo - pad, hi + pad

    view = prof[(prof["Strike"] >= lo) & (prof["Strike"] <= hi)].copy()
    if len(view) >= 2:
        diffs = np.diff(np.sort(view["Strike"].unique()))
        positive_diffs = diffs[diffs > 0]
        step = float(np.min(positive_diffs)) if len(positive_diffs) > 0 else 1.0
    else:
        step = 1.0

    start_k = np.ceil(hi / step) * step
    end_k = np.floor(lo / step) * step
    n_steps = int(round((start_k - end_k) / step)) + 1 if step > 0 else 0
    if 2 <= n_steps <= 250:
        grid_strikes = np.round(np.arange(start_k, end_k - step * 0.5, -step), 4)
        grid_df = pd.DataFrame({"Strike": grid_strikes})
        view = grid_df.merge(view, on="Strike", how="left").fillna(0.0)
    else:
        view = view.sort_values("Strike", ascending=False).reset_index(drop=True)

    strikes_labels = [_fmt_strike(s) for s in view["Strike"]]
    max_abs_y = max(
        float(view["Call_GEX"].max()) if not view.empty else 0.0,
        abs(float(view["Put_GEX"].min())) if not view.empty else 0.0,
        1.0,
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=strikes_labels,
            y=view["Call_GEX"],
            name="Call GEX",
            marker=dict(color="#00e600", line=dict(width=0)),
            width=0.42,
            hovertemplate="Strike: %{x}<br>Call GEX: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=strikes_labels,
            y=view["Put_GEX"],
            name="Put GEX",
            marker=dict(color="#d9261c", line=dict(width=0)),
            width=0.42,
            hovertemplate="Strike: %{x}<br>Put GEX: $%{y:,.2f}<extra></extra>",
        )
    )

    fig.add_hline(y=0, line_width=1.4, line_color="#ffffff")

    if call_wall is not None and call_wall_gex is not None:
        cw_lbl = _fmt_strike(call_wall)
        if cw_lbl in strikes_labels:
            fig.add_annotation(
                x=cw_lbl,
                y=float(call_wall_gex),
                text=f"<b>Call Wall: {cw_lbl}</b><br>{_fmt_gex_exact(call_wall_gex)}",
                showarrow=True,
                arrowhead=2,
                arrowsize=0.9,
                arrowwidth=1.2,
                arrowcolor="#00e600",
                ax=0,
                ay=-34,
                font=dict(color="#00e600", size=11, family="monospace"),
                bgcolor="rgba(0,0,0,0.85)",
                bordercolor="#00e600",
                borderwidth=1,
                borderpad=4,
            )

    if put_wall is not None and put_wall_gex is not None:
        pw_lbl = _fmt_strike(put_wall)
        if pw_lbl in strikes_labels:
            fig.add_annotation(
                x=pw_lbl,
                y=float(put_wall_gex),
                text=f"<b>Put Wall: {pw_lbl}</b><br>{_fmt_gex_exact(put_wall_gex)}",
                showarrow=True,
                arrowhead=2,
                arrowsize=0.9,
                arrowwidth=1.2,
                arrowcolor="#d9261c",
                ax=0,
                ay=36,
                font=dict(color="#ff4d4d", size=11, family="monospace"),
                bgcolor="rgba(0,0,0,0.85)",
                bordercolor="#d9261c",
                borderwidth=1,
                borderpad=4,
            )

    n_bars = len(strikes_labels)
    dtick_step = max(1, int(round(n_bars / 12)))

    cw_title = f"{_fmt_strike(call_wall)} ({_fmt_gex_exact(call_wall_gex)})" if call_wall is not None else "–"
    pw_title = f"{_fmt_strike(put_wall)} ({_fmt_gex_exact(put_wall_gex)})" if put_wall is not None else "–"

    fig.update_layout(
        height=520,
        template="plotly_dark",
        barmode="overlay",
        bargap=0.45,
        paper_bgcolor="#000000",
        plot_bgcolor="#000000",
        margin=dict(l=16, r=16, t=58, b=64),
        hovermode="x unified",
        showlegend=False,
        font=dict(size=12, color="#ffffff", family="monospace"),
        title=dict(
            text=(
                f"<b>{ativo} · GEX 0DTE</b> | Spot: <b>{spot:,.2f}</b> | "
                f"<span style='color:#00e600'>Call Wall: {cw_title}</span> | "
                f"<span style='color:#ff4d4d'>Put Wall: {pw_title}</span>"
            ),
            font=dict(size=13, color="#ffffff"),
            x=0.01,
        ),
    )
    fig.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=strikes_labels,
        tickangle=-90,
        dtick=dtick_step,
        tickfont=dict(size=13, color="#ffffff", family="monospace"),
        showgrid=False,
        zeroline=False,
        linecolor="rgba(255,255,255,0.25)",
    )
    fig.update_yaxes(
        range=[-max_abs_y * 1.28, max_abs_y * 1.28],
        showticklabels=False,
        showgrid=False,
        zeroline=False,
    )
    return fig


def build_gex_intraday_figure(ativo: str, hist: pd.DataFrame) -> go.Figure:
    x = hist["Bucket_NY"].astype(str)
    colors = [UP if v >= 0 else DOWN for v in hist["Net_GEX"]]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=x, y=hist["Net_GEX"], name="Net GEX (snapshot do bloco)", marker_color=colors, opacity=0.75,
        hovertemplate="%{x} ET<br>Net GEX %{y:,.2f}<extra></extra>"), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=x, y=hist["Cum_Dia"], name="GEX acumulado do dia", mode="lines+markers",
        line=dict(color="#60a5fa", width=2.2), marker=dict(size=5),
        hovertemplate="%{x} ET<br>Acumulado %{y:,.2f}<extra></extra>"), secondary_y=True)
    fig.update_layout(
        height=340, template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)",
        margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        font=dict(size=11),
        title=dict(text=f"{ativo} · GEX acumulado ao longo do dia", font=dict(size=13)),
    )
    fig.update_xaxes(type="category", title_text=f"Horário (ET, blocos de {GEX_HISTORY_BUCKET_MIN} min)",
                     showgrid=False)
    fig.update_yaxes(title_text="Net GEX do bloco ($)", tickformat=".2s",
                     gridcolor="rgba(255,255,255,0.06)", secondary_y=False)
    fig.update_yaxes(title_text="Acumulado do dia ($)", tickformat=".2s", showgrid=False, secondary_y=True)
    return fig


def render_dex_gex_chain_section(
    active_assets: List[str], rows: List[Dict[str, object]], errors: Dict[str, str]
) -> None:
    st.subheader("DEX, GEX, Vanna, Charm & Superfície · Cadeia Completa (BSM + IV)")
    chain_frames: List[pd.DataFrame] = []
    summary_rows: List[Dict[str, object]] = []
    surface_rows: List[Dict[str, object]] = []

    by_asset = {str(r["Ativo"]): r for r in rows}
    for ativo in active_assets:
        r = by_asset.get(ativo)
        cdf = r.get("Chain_Exposures") if isinstance(r, dict) else None
        smet = r.get("Surface_Metrics") if isinstance(r, dict) else {}
        if cdf is not None and isinstance(cdf, pd.DataFrame) and not cdf.empty:
            chain_frames.append(cdf)
            summary_rows.append({
                "Ativo": ativo,
                "Spot": float(cdf["spot"].iloc[0]),
                "Contratos": int(len(cdf)),
                "OI Total": int(cdf["openInterest"].sum()),
                "Volume Total": int(cdf["volume"].fillna(0).sum()),
                "Net DEX (Ações)": float(cdf["dex_shares"].sum()),
                "Net DEX ($)": float(cdf["dex_notional_usd"].sum()),
                "Net GEX 1% ($)": float(cdf["gex_notional_usd"].sum()),
                "Net Vanna ($)": float(cdf["vex_notional_usd"].sum()),
                "Net Charm ($)": float(cdf["charm_notional_usd"].sum()),
            })
            term_txt = " | ".join(f"{e[5:]}: {iv:.1%}" for e, iv in (smet.get("term_structure") or [])) or "-"
            surface_rows.append({
                "Ativo": ativo,
                "IV ATM": smet.get("iv_atm", np.nan),
                "Skew 25Δ (P-C)": smet.get("skew_25d", np.nan),
                "RR 25Δ (C-P)": smet.get("rr_25d", np.nan),
                "P/C OI": smet.get("pc_oi", np.nan),
                "P/C Vol": smet.get("pc_vol", np.nan),
                "Prêmio Calls ($)": smet.get("prem_c", np.nan),
                "Prêmio Puts ($)": smet.get("prem_p", np.nan),
                "Termo (IV ATM)": term_txt,
            })
        else:
            summary_rows.append({
                "Ativo": ativo,
                "Spot": float(r["Spot"]) if isinstance(r, dict) and r.get("Spot") is not None else np.nan,
                "Contratos": 0,
                "OI Total": 0,
                "Volume Total": 0,
                "Net DEX (Ações)": np.nan,
                "Net DEX ($)": np.nan,
                "Net GEX 1% ($)": np.nan,
                "Net Vanna ($)": np.nan,
                "Net Charm ($)": np.nan,
            })

    df_sum = pd.DataFrame(summary_rows)
    stretch(
        st.dataframe,
        df_sum.style.format({
            "Spot": "{:,.2f}",
            "Contratos": "{:,.0f}",
            "OI Total": "{:,.0f}",
            "Volume Total": "{:,.0f}",
            "Net DEX (Ações)": "{:+,.0f}",
            "Net DEX ($)": "${:+,.2f}",
            "Net GEX 1% ($)": "${:+,.2f}",
            "Net Vanna ($)": "${:+,.2f}",
            "Net Charm ($)": "${:+,.2f}",
        }, na_rep="-"),
        hide_index=True,
    )

    if surface_rows:
        with st.expander("Volatilidade, Skew 25Δ, Fluxo P/C e Estrutura a Termo"):
            df_surf = pd.DataFrame(surface_rows)
            stretch(
                st.dataframe,
                df_surf.style.format({
                    "IV ATM": "{:.2%}",
                    "Skew 25Δ (P-C)": "{:+.2%}",
                    "RR 25Δ (C-P)": "{:+.2%}",
                    "P/C OI": "{:.2f}",
                    "P/C Vol": "{:.2f}",
                    "Prêmio Calls ($)": "${:,.0f}",
                    "Prêmio Puts ($)": "${:,.0f}",
                }, na_rep="-"),
                hide_index=True,
            )

    if chain_frames:
        all_chains = pd.concat(chain_frames, ignore_index=True)
        with st.expander("Detalhe da cadeia (Delta, Gamma, Vanna, Charm, DEX e GEX por contrato)"):
            sel_chain_asset = st.selectbox(
                "Filtrar ativo",
                options=["TODOS"] + sorted(all_chains["ticker"].unique().tolist()),
                key="dex_gex_chain_filter",
            )
            view_chain = (
                all_chains if sel_chain_asset == "TODOS"
                else all_chains[all_chains["ticker"] == sel_chain_asset]
            )
            stretch(
                st.dataframe,
                view_chain.head(500).style.format({
                    "T": "{:.4f}",
                    "strike": "{:,.2f}",
                    "spot": "{:,.2f}",
                    "bid": "{:,.2f}",
                    "ask": "{:,.2f}",
                    "mid_price": "{:,.2f}",
                    "lastPrice": "{:,.2f}",
                    "impliedVolatility": "{:.2%}",
                    "iv_used": "{:.2%}",
                    "delta": "{:+.4f}",
                    "gamma": "{:.6f}",
                    "vanna": "{:+.6f}",
                    "charm": "{:+.6f}",
                    "dex_shares": "{:+,.0f}",
                    "dex_notional_usd": "${:+,.2f}",
                    "gex_notional_usd": "${:+,.2f}",
                    "vex_notional_usd": "${:+,.2f}",
                    "charm_notional_usd": "${:+,.2f}",
                    "prem_est_usd": "${:,.0f}",
                }, na_rep="-"),
                hide_index=True,
            )
            if len(view_chain) > 500:
                st.caption(f"Exibindo as primeiras 500 linhas de {len(view_chain):,} contratos válidos.")

    if errors:
        st.caption("Avisos na coleta da cadeia: " + "; ".join(f"{k}: {v}" for k, v in errors.items()))


def render_gex_panel() -> None:
    active_map = _get_active_gex_assets()
    active_names = list(active_map.keys())
    header_assets = " · ".join(active_names) if active_names else "Nenhum ativo selecionado"
    st.subheader(f"GEX 0DTE · {header_assets}")

    if not active_names:
        st.info("Nenhum ativo selecionado para o GEX. Use a barra lateral para adicionar ou restaurar ativos.")
        return

    assets_tuple = tuple(
        (
            ativo,
            str(cfg["yf"]),
            tuple(sorted(cfg["roots"])) if isinstance(cfg.get("roots"), (set, list, tuple)) else (),
        )
        for ativo, cfg in active_map.items()
    )

    try:
        rows, errors = fetch_gex_0dte(assets_tuple)
    except Exception:
        st.warning("Não foi possível obter os dados do Yahoo Finance agora.")
        return

    today_occ = datetime.now(TIMEZONE_NY).strftime("%y%m%d")
    hist = {a: gex_history_today(a, today_occ) for a in active_names}
    by_asset = {str(r["Ativo"]): r for r in rows}

    cols = st.columns(len(active_names))
    for col, ativo in zip(cols, active_names):
        h = hist[ativo]
        cum = float(h["Cum_Dia"].iloc[-1]) if not h.empty else None
        col.markdown(_gex_card(ativo, by_asset.get(ativo), errors.get(ativo), cum), unsafe_allow_html=True)

    available = [a for a in active_names if a in by_asset and not by_asset[a]["Perfil"].empty]
    if available:
        c_sel, c_win = st.columns([2, 1])
        with c_sel:
            sel = st.radio("Ativo do gráfico", available, horizontal=True, key="gex_chart_asset")
        with c_win:
            win = st.slider("Janela de strikes (± % do spot)", 1, 10, 5, key="gex_chart_window")
        stretch(
            st.plotly_chart,
            build_gex_profile_figure(sel, by_asset[sel], float(win)),
            key="chart_gex_profile",
            config={"displayModeBar": False},
        )
        h_sel = hist[sel]
        if h_sel.empty:
            st.info(
                "GEX acumulado do dia: aguardando os primeiros snapshots. Eles só são gravados durante o "
                "pregão regular (09:30–16:00 ET) e com o app aberto; o Yahoo não fornece histórico de opções."
            )
        else:
            stretch(
                st.plotly_chart,
                build_gex_intraday_figure(sel, h_sel),
                key="chart_gex_intraday",
                config={"displayModeBar": False},
            )

    if rows:
        with st.expander("Detalhe do GEX 0DTE (valores exatos)"):
            df_gex = pd.DataFrame(rows)[
                [
                    "Ativo", "YF_Ticker", "Spot", "Call_GEX", "Put_GEX", "Net_GEX",
                    "Call_Wall", "Call_Wall_GEX", "Put_Wall", "Put_Wall_GEX",
                    "Contratos", "Data_NY",
                ]
            ]
            stretch(
                st.dataframe,
                df_gex.style.format({
                    "Spot": "{:,.2f}",
                    "Call_GEX": "${:+,.2f}",
                    "Put_GEX": "${:+,.2f}",
                    "Net_GEX": "${:+,.2f}",
                    "Call_Wall": "{:,.2f}",
                    "Call_Wall_GEX": "${:+,.2f}",
                    "Put_Wall": "{:,.2f}",
                    "Put_Wall_GEX": "${:+,.2f}",
                }, na_rep="-"),
                hide_index=True,
            )

    render_dex_gex_chain_section(active_names, rows, errors)

    st.caption(
        "Fonte: cadeia de opções do Yahoo Finance (yfinance, com atraso). "
        "Quando a IV do Yahoo vem ausente/zerada, é estimada por bisseção BSM / Brent a partir do preço. "
        f"No GEX 0DTE (r = {GEX_RISK_FREE:.0%}, q = {GEX_DIV_YIELD:.0%}, tempo mínimo de {GEX_MIN_T_MINUTES} min; "
        "IV < 1% ignorada), GEX = gamma × OI × volume × 100 × spot² × 0,01. "
        "Na cadeia completa, são exibidos DEX, GEX 1%, Vanna, Charm, Skew 25Δ, P/C OI/Volume e estrutura a termo."
    )


# ----------------------------------------------------------------------------
# Dashboard
# ----------------------------------------------------------------------------
def render_dashboard(
    rsi_len: int,
    ma_len: int,
    include_extended: bool,
    closed_only: bool,
    candles_chart: int,
    ncols: int,
    rss_weights: Dict[str, float],
    show_gex: bool = True,
) -> None:
    try:
        with st.spinner("Atualizando cotações..."):
            data_map = fetch_and_process_data(
                tuple(TICKERS), int(rsi_len), int(ma_len), include_extended, closed_only
            )
    except RuntimeError:
        st.error("Não foi possível obter dados do Yahoo Finance no momento. Tente novamente em instantes.")
        return

    rows = []
    rss_inputs = []
    acima_count = 0
    ema30m_above_count = 0
    ema30m_below_count = 0
    vwap_above_count = 0
    vwap_below_count = 0
    z_pos, z_neg = 0, 0
    rsi_col, ma_col = f"RSI ({rsi_len})", f"Média RSI ({ma_len})"

    for ticker in TICKERS:
        df = data_map.get(ticker)
        if df is None:
            continue
        last, prev = df.iloc[-1], df.iloc[-2]
        is_above, was_above = bool(last["Acima_Media"]), bool(prev["Acima_Media"])
        acima_count += is_above

        above_30m = last["Above_EMA8_30m"]
        if pd.notna(above_30m):
            if bool(above_30m):
                ema30m_above_count += 1
                ema30m_status = "ACIMA"
            else:
                ema30m_below_count += 1
                ema30m_status = "ABAIXO"
        else:
            ema30m_status = "-"

        vwap_val = float(last["VWAP_RTH"]) if pd.notna(last["VWAP_RTH"]) else np.nan
        above_vwap = last["Above_VWAP_RTH"]
        if pd.notna(above_vwap):
            if bool(above_vwap):
                vwap_above_count += 1
                vwap_status = "ACIMA"
            else:
                vwap_below_count += 1
                vwap_status = "ABAIXO"
        else:
            vwap_status = "-"

        daily_chg = float(last["Daily_Change_Pct"]) if pd.notna(last["Daily_Change_Pct"]) else np.nan

        z_val = float(last["Z_Score_20d"]) if pd.notna(last["Z_Score_20d"]) else np.nan
        z_raw_val = float(last["Z_Raw_20d"]) if pd.notna(last["Z_Raw_20d"]) else np.nan
        if pd.notna(z_val):
            z_pos += z_val > 0
            z_neg += z_val < 0
        if pd.notna(z_raw_val):
            s_i = -1.0 if ticker in INVERTED_TICKERS else 1.0
            w_i = float(rss_weights.get(ticker, 1.0))
            rss_inputs.append((label(ticker), z_raw_val, s_i, w_i))
        z_amp = float(last["Z_Score_Amp_20d"]) if pd.notna(last["Z_Score_Amp_20d"]) else np.nan

        if is_above and not was_above:
            evento = "CRUZOU PARA CIMA"
        elif not is_above and was_above:
            evento = "CRUZOU PARA BAIXO"
        else:
            evento = "Mantendo tendência"

        rows.append({
            "Grupo": GROUP_OF[ticker],
            "Ativo": label(ticker),
            "Último Candle (BRT)": df.index[-1].strftime("%d/%m %H:%M"),
            "Preço": fmt_price(ticker, float(last["Close"])),
            "VWAP RTH (1m)": fmt_price(ticker, vwap_val),
            "Status VWAP": vwap_status,
            "Var. Dia (%)": daily_chg,
            rsi_col: float(last["RSI"]),
            ma_col: float(last["RSI_MA"]),
            "Spread (RSI - MA)": float(last["Spread"]),
            "EMA 8 (30m)": ema30m_status,
            "Z-Score (20d)": z_val,
            "Z-Score Amp (20d)": z_amp,
            "Status 15m": "ACIMA DA MÉDIA" if is_above else "ABAIXO DA MÉDIA",
            "Sinal Último Candle": evento,
        })

    summary_df = pd.DataFrame(rows)
    total = len(summary_df)
    rss_val, rss_regime, rss_color, rss_detail_df = calculate_risk_sentiment_score(rss_inputs)
    rss_eq_val, rss_eq_regime, rss_eq_color = calculate_unweighted_rss(rss_detail_df)

    render_summary_panel(
        int(acima_count), int(total),
        int(ema30m_above_count), int(ema30m_below_count),
        int(vwap_above_count), int(vwap_below_count),
        int(z_pos), int(z_neg),
        rss_val, rss_regime, rss_color,
        rss_eq_val, rss_eq_regime, rss_eq_color,
    )

    if not rss_detail_df.empty:
        with st.expander("Detalhe e Contribuição do Risk Sentiment Score (RSS_t)"):
            col_chart, col_tbl = st.columns([1.15, 1.0])
            with col_chart:
                chart_mode = st.radio(
                    "Visualização do gráfico",
                    options=["Ponderado", "Sem ponderação"],
                    horizontal=True,
                    key="rss_chart_mode",
                )
                chart_col = "Contrib. Pond." if chart_mode == "Ponderado" else "Contrib. s/ Pond."
                stretch(
                    st.plotly_chart,
                    build_rss_contribution_figure(rss_detail_df, chart_col),
                    key="chart_rss_contrib",
                    config={"displayModeBar": False},
                )
            with col_tbl:
                stretch(
                    st.dataframe,
                    rss_detail_df.style.format({
                        "w_i": "{:.2f}",
                        "Z_raw": "{:+.2f}",
                        "s_i * Z_i": "{:+.2f}",
                        "Contrib. Pond.": "{:+.4f}",
                        "Contrib. s/ Pond.": "{:+.4f}",
                    }),
                    hide_index=True,
                )

    if show_gex:
        render_gex_panel()

    missing = [label(t) for t in TICKERS if t not in data_map]
    if missing:
        st.caption(f"Sem dados suficientes agora: {', '.join(missing)}")

    def hl_status(v):
        if v in ("ACIMA DA MÉDIA", "ACIMA"):
            return f"background-color: rgba(16,185,129,0.25); color: {UP}; font-weight: bold;"
        if v in ("ABAIXO DA MÉDIA", "ABAIXO"):
            return f"background-color: rgba(239,68,68,0.25); color: {DOWN}; font-weight: bold;"
        return ""

    def hl_daily(v):
        if pd.isna(v):
            return ""
        if v > 0:
            return f"color: {UP}; font-weight: bold;"
        if v < 0:
            return f"color: {DOWN}; font-weight: bold;"
        return ""

    def hl_event(v):
        if "CIMA" in v:
            return f"color: {UP}; font-weight: bold;"
        if "BAIXO" in v:
            return f"color: {DOWN}; font-weight: bold;"
        return "color: #888888;"

    def hl_z(v):
        if pd.isna(v):
            return ""
        if v > 1.5:
            return f"background-color: rgba(16,185,129,0.2); color: {UP}; font-weight: bold;"
        if v < -1.5:
            return f"background-color: rgba(239,68,68,0.2); color: {DOWN}; font-weight: bold;"
        return ""

    styled = _style_map(summary_df.style, hl_status, ["Status 15m", "EMA 8 (30m)", "Status VWAP"])
    styled = _style_map(styled, hl_daily, ["Var. Dia (%)"])
    styled = _style_map(styled, hl_event, ["Sinal Último Candle"])
    styled = _style_map(styled, hl_z, ["Z-Score (20d)", "Z-Score Amp (20d)"])
    styled = styled.format({
        "Var. Dia (%)": "{:+.2f}%",
        rsi_col: "{:.2f}",
        ma_col: "{:.2f}",
        "Spread (RSI - MA)": "{:+.2f}",
        "Z-Score (20d)": "{:+.2f}",
        "Z-Score Amp (20d)": "{:+.2f}",
    }, na_rep="-")

    stretch(st.dataframe, styled, hide_index=True)
    st.caption(
        "VWAP RTH (1m) ancorada em 09:30 ET calculada apenas para ETFs e Ações com volume positivo "
        "(Forex, índices e ativos sem volume confiável exibem '-'). "
        "VIX, DXY, IEF e SHY usam leitura invertida nos indicadores de viés e no RSS_t. "
        "Z-Score Amp = z-score do retorno logarítmico da amplitude diária contra os 20 pregões anteriores"
        + (" (apenas pregões completos)." if closed_only else " (inclui o dia em andamento).")
    )

    st.subheader(f"RSI({rsi_len}) vs. Média ({ma_len}) — Gráfico de 15 Minutos")
    tabs = st.tabs(list(TICKER_GROUPS))
    for tab, (group, tks) in zip(tabs, TICKER_GROUPS.items()):
        with tab:
            active = [t for t in tks if t in data_map]
            if not active:
                st.info("Sem dados para este grupo no momento.")
                continue
            fig = build_group_figure(active, data_map, candles_chart, ncols)
            stretch(st.plotly_chart, fig, key=f"chart_{group}", config={"displayModeBar": False})


def main() -> None:
    _init_gex_state()
    st.title("VIÉS MACRO 15M")

    with st.sidebar:
        st.header("Parâmetros")
        rsi_len = st.number_input("Período RSI", min_value=2, max_value=50, value=RSI_PERIOD)
        ma_len = st.number_input("Média Móvel no RSI (SMA)", min_value=2, max_value=50, value=RSI_MA_PERIOD)
        include_extended = st.checkbox("Incluir Pré / After-Market", value=False)
        closed_only = st.checkbox("Somente candles fechados (sem repaint)", value=True)
        auto_refresh = st.checkbox("Auto-atualizar (30s)", value=True)
        show_gex = st.checkbox("Mostrar GEX 0DTE & DEX (Yahoo)", value=True)
        candles_chart = st.slider("Candles visíveis no gráfico", min_value=30, max_value=150, value=78)
        ncols = st.slider("Colunas de gráficos", min_value=2, max_value=4, value=3)

        st.header("Ativos do GEX")
        st.caption(f"Ativos: {', '.join(st.session_state['gex_active_order']) or 'nenhum'}")
        new_gex_raw = st.text_input(
            "Adicionar ticker (ex.: IWM, AAPL, ^RUT)",
            value="",
            placeholder="Ex.: IWM ou IWM:IWM",
            key="gex_new_asset_input",
        )
        if stretch(st.button, "Adicionar ao GEX", key="btn_add_gex_asset"):
            try:
                ativo_key, yf_sym, custom_roots = _parse_new_gex_asset(new_gex_raw)
                cfg_map = st.session_state["gex_assets_config"]
                order_list = st.session_state["gex_active_order"]
                if ativo_key not in cfg_map:
                    cfg_map[ativo_key] = {"yf": yf_sym, "roots": custom_roots or set()}
                elif custom_roots:
                    cfg_map[ativo_key]["roots"] = custom_roots
                if ativo_key not in order_list:
                    order_list.append(ativo_key)
                st.cache_data.clear()
                st.rerun()
            except ValueError as err:
                st.warning(str(err))

        to_remove = st.multiselect(
            "Excluir ativos do GEX",
            options=list(st.session_state["gex_active_order"]),
            default=[],
            key="gex_remove_multiselect",
        )
        col_del, col_rst = st.columns(2)
        with col_del:
            if stretch(st.button, "Excluir", key="btn_del_gex_asset"):
                if to_remove:
                    st.session_state["gex_active_order"] = [
                        a for a in st.session_state["gex_active_order"] if a not in set(to_remove)
                    ]
                    st.cache_data.clear()
                    st.rerun()
        with col_rst:
            if stretch(st.button, "Restaurar", key="btn_rst_gex_asset"):
                st.session_state["gex_assets_config"] = {
                    k: {"yf": v["yf"], "roots": set(v["roots"])}
                    for k, v in DEFAULT_GEX_ASSETS.items()
                }
                st.session_state["gex_active_order"] = list(DEFAULT_GEX_ASSETS.keys())
                st.cache_data.clear()
                st.rerun()

        st.header("Pesos RSS_t (w_i)")
        weight_mode = st.radio(
            "Esquema de pesos",
            options=["Ponderado (padrão)", "Pesos iguais (1.0)", "Ajuste manual"],
            index=0,
        )

        rss_weights: Dict[str, float] = {t: 1.0 for t in TICKERS}
        if weight_mode == "Ponderado (padrão)":
            rss_weights.update(DEFAULT_RSS_WEIGHTS)
        elif weight_mode == "Ajuste manual":
            rss_weights.update(DEFAULT_RSS_WEIGHTS)
            for key_t in ["^GSPC", "^NDX", "^VIX", "DX-Y.NYB", "HYG", "XLF"]:
                rss_weights[key_t] = st.number_input(
                    f"Peso {label(key_t)}",
                    min_value=0.0,
                    max_value=5.0,
                    step=0.25,
                    value=float(rss_weights[key_t]),
                )

        if stretch(st.button, "Atualizar Agora"):
            st.cache_data.clear()

    args = (
        int(rsi_len),
        int(ma_len),
        include_extended,
        closed_only,
        candles_chart,
        ncols,
        rss_weights,
        show_gex,
    )

    if auto_refresh:
        @st.fragment(run_every=30)
        def auto_updating_view():
            render_dashboard(*args)

        auto_updating_view()
    else:
        render_dashboard(*args)


if __name__ == "__main__":
    main()
