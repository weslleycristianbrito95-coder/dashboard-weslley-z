from __future__ import annotations

import inspect
import math
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from scipy.special import ndtr
from scipy.stats import spearmanr

# ============================================================
# CONFIG
# ============================================================
APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "market_data.sqlite"
TZ_NY = "America/New_York"
REFRESH_SECONDS = 300
MIN_GAP_SECONDS = REFRESH_SECONDS - 60  # tolerância: evita coletas duplicadas entre sessões/abas
TICKERS = ["SPY", "QQQ"]
REF_SYMBOL = "SPY"  # ativo de referência para retornos e estatísticas (RTH, sem sessão noturna)
RTH_START = "09:30"
RTH_END = "16:00"
DEFAULT_RATE = 0.04
MIN_IV = 0.005  # heurística: o Yahoo devolve ~1e-5 como "IV inexistente"; isso destrói gamma/GEX
MAX_IV = 5.0
MIN_SESSIONS_FOR_STATS = 20

st.set_page_config(
    page_title="Options Sentiment | SPY + QQQ",
    page_icon="📊",
    layout="wide",
)


def _stretch(fn: Any) -> dict[str, Any]:
    """Compatível com Streamlit novo (width='stretch') e antigo (use_container_width)."""
    params = inspect.signature(fn).parameters
    return {"width": "stretch"} if "width" in params else {"use_container_width": True}


OHLC_MAP = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}

SUMMARY_COLS = [
    "call_volume", "put_volume", "put_call_volume", "call_oi", "put_oi", "put_call_oi",
    "call_premium_proxy", "put_premium_proxy", "volume_delta_proxy",
    "gex_call_proxy", "gex_put_proxy", "gex_net_proxy",
    "valid_quotes_pct", "valid_iv_pct", "contracts", "underlying_price",
]

# ============================================================
# DATABASE
# ============================================================
@contextmanager
def db() -> Iterator[sqlite3.Connection]:
    """Abre, confirma e FECHA a conexão (sqlite3 'with' sozinho não fecha -> vazamento)."""
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with db() as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("""
        CREATE TABLE IF NOT EXISTS option_snapshots (
            snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
            captured_at_utc TEXT NOT NULL,
            ticker TEXT NOT NULL,
            expiration TEXT NOT NULL,
            option_type TEXT NOT NULL,
            contract_symbol TEXT,
            strike REAL,
            last_trade_date TEXT,
            last_price REAL,
            bid REAL,
            ask REAL,
            volume REAL,
            open_interest REAL,
            implied_volatility REAL,
            in_the_money INTEGER,
            underlying_price REAL,
            data_quality TEXT
        )
        """)
        con.execute("""
        CREATE INDEX IF NOT EXISTS idx_options_time_ticker
        ON option_snapshots(captured_at_utc, ticker)
        """)
        con.execute("""
        CREATE INDEX IF NOT EXISTS idx_options_ticker_time
        ON option_snapshots(ticker, captured_at_utc)
        """)
        con.execute("""
        CREATE TABLE IF NOT EXISTS snapshot_summary (
            captured_at_utc TEXT NOT NULL,
            ticker TEXT NOT NULL,
            call_volume REAL, put_volume REAL, put_call_volume REAL,
            call_oi REAL, put_oi REAL, put_call_oi REAL,
            call_premium_proxy REAL, put_premium_proxy REAL,
            volume_delta_proxy REAL,
            gex_call_proxy REAL, gex_put_proxy REAL, gex_net_proxy REAL,
            valid_quotes_pct REAL, valid_iv_pct REAL, contracts INTEGER,
            underlying_price REAL,
            PRIMARY KEY (captured_at_utc, ticker)
        )
        """)
        con.execute("""
        CREATE TABLE IF NOT EXISTS ref_intraday (
            captured_at_utc TEXT NOT NULL,
            timestamp_ny TEXT NOT NULL,
            open REAL, high REAL, low REAL, close REAL, volume REAL,
            PRIMARY KEY(timestamp_ny)
        )
        """)
        con.execute("""
        CREATE TABLE IF NOT EXISTS ref_daily (
            date TEXT PRIMARY KEY,
            open REAL, high REAL, low REAL, close REAL, volume REAL
        )
        """)


def _py(v: Any) -> Any:
    """Converte para tipos aceitos pelo sqlite (NaN/NaT -> None)."""
    if v is None:
        return None
    if isinstance(v, (str, bytes)):
        return v
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else None
    return v


OPTION_COLS = [
    "captured_at_utc", "ticker", "expiration", "option_type",
    "contract_symbol", "strike", "last_trade_date", "last_price",
    "bid", "ask", "volume", "open_interest", "implied_volatility",
    "in_the_money", "underlying_price", "data_quality",
]


def save_option_rows(df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    rows = [tuple(_py(r.get(c)) for c in OPTION_COLS) for r in df.to_dict("records")]
    with db() as con:
        con.executemany(
            f"INSERT INTO option_snapshots ({','.join(OPTION_COLS)}) "
            f"VALUES ({','.join(['?'] * len(OPTION_COLS))})",
            rows,
        )
    return len(rows)


def save_summary(row: dict[str, Any]) -> None:
    cols = ["captured_at_utc", "ticker"] + SUMMARY_COLS
    with db() as con:
        con.execute(
            f"INSERT OR REPLACE INTO snapshot_summary ({','.join(cols)}) "
            f"VALUES ({','.join(['?'] * len(cols))})",
            tuple(_py(row.get(c)) for c in cols),
        )


def save_ref_intraday(df: pd.DataFrame) -> None:
    if df.empty:
        return
    out = df.copy()
    out.index = pd.to_datetime(out.index, utc=True).tz_convert(TZ_NY)
    now = datetime.now(timezone.utc).isoformat()
    rows = [
        (now, ts.isoformat(),
         safe_float(r.get("Open")), safe_float(r.get("High")),
         safe_float(r.get("Low")), safe_float(r.get("Close")),
         safe_float(r.get("Volume")))
        for ts, r in out.iterrows()
    ]
    with db() as con:
        con.executemany("""
            INSERT OR REPLACE INTO ref_intraday
            (captured_at_utc,timestamp_ny,open,high,low,close,volume)
            VALUES (?,?,?,?,?,?,?)
        """, rows)


def save_ref_daily(df: pd.DataFrame) -> None:
    if df.empty:
        return
    rows = [
        (pd.Timestamp(idx).date().isoformat(),
         safe_float(r.get("Open")), safe_float(r.get("High")),
         safe_float(r.get("Low")), safe_float(r.get("Close")),
         safe_float(r.get("Volume")))
        for idx, r in df.iterrows()
    ]
    with db() as con:
        con.executemany(
            "INSERT OR REPLACE INTO ref_daily(date,open,high,low,close,volume) VALUES (?,?,?,?,?,?)",
            rows,
        )


def load_latest_chain(ticker: str) -> pd.DataFrame:
    """Somente o snapshot mais recente do ativo (não carrega o histórico inteiro)."""
    with db() as con:
        df = pd.read_sql_query(
            """SELECT * FROM option_snapshots
               WHERE ticker=? AND captured_at_utc=(
                   SELECT MAX(captured_at_utc) FROM option_snapshots WHERE ticker=?)""",
            con, params=(ticker, ticker),
        )
    return df


def load_summary(ticker: str, limit: int = 50000) -> pd.DataFrame:
    with db() as con:
        df = pd.read_sql_query(
            """SELECT * FROM (SELECT * FROM snapshot_summary WHERE ticker=?
               ORDER BY captured_at_utc DESC LIMIT ?) ORDER BY captured_at_utc""",
            con, params=(ticker, limit),
        )
    if not df.empty:
        df["captured_at_utc"] = pd.to_datetime(df["captured_at_utc"], utc=True, format="ISO8601")
    return df


def load_ref_daily() -> pd.DataFrame:
    with db() as con:
        df = pd.read_sql_query("SELECT * FROM ref_daily ORDER BY date", con)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
    return df


def load_ref_intraday(days: int = 7) -> pd.DataFrame:
    # Filtra pelo horário da barra (não pelo horário da coleta, que é regravado a cada REPLACE).
    with db() as con:
        df = pd.read_sql_query(
            "SELECT * FROM ref_intraday ORDER BY timestamp_ny DESC LIMIT ?",
            con, params=(days * 100,),
        )
    if df.empty:
        return df
    # utc=True evita falha/objeto misto quando há offsets diferentes (mudança de horário de verão).
    df["timestamp_ny"] = pd.to_datetime(df["timestamp_ny"], utc=True, format="ISO8601").dt.tz_convert(TZ_NY)
    df = df.set_index("timestamp_ny").sort_index()
    cutoff = pd.Timestamp.now(tz=TZ_NY) - pd.Timedelta(days=days)
    return df[df.index >= cutoff]


# ============================================================
# DATA HELPERS / VALIDATION
# ============================================================
def safe_float(x: Any) -> float | None:
    try:
        if x is None or pd.isna(x):
            return None
        v = float(x)
        return v if np.isfinite(v) else None
    except Exception:
        return None


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def valid_quote_mask(df: pd.DataFrame) -> pd.Series:
    b, a = _num(df, "bid"), _num(df, "ask")
    return b.ge(0) & a.ge(b) & a.gt(0)


def valid_iv_mask(df: pd.DataFrame) -> pd.Series:
    return _num(df, "implied_volatility").between(MIN_IV, MAX_IV)


def add_quality(df: pd.DataFrame) -> pd.Series:
    bid, ask = _num(df, "bid"), _num(df, "ask")
    vol, oi, strike = _num(df, "volume"), _num(df, "open_interest"), _num(df, "strike")
    both = bid.notna() & ask.notna()
    checks = [
        (bid.isna() | ask.isna(), "missing_bid_ask"),
        (both & (ask < bid), "crossed_market"),
        (both & (ask >= bid) & (ask <= 0), "zero_quote"),
        (vol.isna() | (vol < 0), "invalid_volume"),
        (oi.isna() | (oi < 0), "invalid_oi"),
        (~valid_iv_mask(df), "invalid_iv"),
        (strike.isna() | (strike <= 0), "invalid_strike"),
    ]
    parts = [np.where(m.to_numpy(), name, "") for m, name in checks]
    flags = ["|".join(p for p in row if p) or "ok" for row in zip(*parts)]
    return pd.Series(flags, index=df.index)


def fetch_underlying_price(ticker: str) -> float | None:
    try:
        tk = yf.Ticker(ticker)
        hist = tk.history(period="1d", interval="1m", auto_adjust=False)
        if hist.empty:
            hist = tk.history(period="5d", interval="1d", auto_adjust=False)
        if hist.empty:
            return None
        return safe_float(hist["Close"].dropna().iloc[-1])
    except Exception:
        return None


def fetch_options_snapshot(
    ticker: str, capture: str, max_expirations: int = 8
) -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []
    tk = yf.Ticker(ticker)
    try:
        expirations = list(tk.options)
    except Exception as e:
        return pd.DataFrame(), [f"{ticker}: falha ao obter vencimentos: {e}"]
    if not expirations:
        return pd.DataFrame(), [f"{ticker}: Yahoo não retornou vencimentos."]

    underlying = fetch_underlying_price(ticker)
    if underlying is None:
        warnings.append(f"{ticker}: preço do ativo indisponível; Greeks/GEX ficarão vazios.")
    records = []

    for expiry in expirations[:max_expirations]:
        try:
            chain = tk.option_chain(expiry)
        except Exception as e:
            warnings.append(f"{ticker} {expiry}: falha na cadeia: {e}")
            continue

        for option_type, chain_df in [("CALL", chain.calls), ("PUT", chain.puts)]:
            if chain_df is None or chain_df.empty:
                continue
            src = chain_df.reset_index(drop=True)
            ltd = pd.to_datetime(
                src["lastTradeDate"] if "lastTradeDate" in src.columns
                else pd.Series(pd.NaT, index=src.index),
                utc=True, errors="coerce",
            ).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            temp = pd.DataFrame({
                "captured_at_utc": capture,
                "ticker": ticker,
                "expiration": expiry,
                "option_type": option_type,
                "contract_symbol": src["contractSymbol"] if "contractSymbol" in src.columns else None,
                "strike": _num(src, "strike"),
                "last_trade_date": ltd,
                "last_price": _num(src, "lastPrice"),
                "bid": _num(src, "bid"),
                "ask": _num(src, "ask"),
                "volume": _num(src, "volume"),
                "open_interest": _num(src, "openInterest"),
                "implied_volatility": _num(src, "impliedVolatility"),
                "in_the_money": src["inTheMoney"] if "inTheMoney" in src.columns else None,
                "underlying_price": underlying if underlying is not None else np.nan,
            })
            temp["data_quality"] = add_quality(temp)
            records.append(temp)

    if not records:
        return pd.DataFrame(), warnings + [f"{ticker}: nenhuma cadeia válida."]
    return pd.concat(records, ignore_index=True), warnings


def fetch_ref_data() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    warnings: list[str] = []
    try:
        ref = yf.Ticker(REF_SYMBOL)
        intraday = ref.history(period="30d", interval="5m", auto_adjust=False)
        # Diário ajustado por dividendos: evita queda artificial de ~0,3% no dia ex-dividendo do SPY.
        daily = ref.history(period="2y", interval="1d", auto_adjust=True)
        if intraday.empty:
            warnings.append(f"Yahoo não retornou candles intradiários de {REF_SYMBOL}.")
        if daily.empty:
            warnings.append(f"Yahoo não retornou histórico diário de {REF_SYMBOL}.")
        return intraday, daily, warnings
    except Exception as e:
        return pd.DataFrame(), pd.DataFrame(), [f"Falha ao coletar {REF_SYMBOL}: {e}"]


# ============================================================
# GREEKS: Black-Scholes (vetorizado, sem dividendos)
# ============================================================
def bs_greeks_vec(
    S: np.ndarray, K: np.ndarray, T: np.ndarray, r: float, sigma: np.ndarray, is_call: np.ndarray
) -> dict[str, np.ndarray]:
    n = len(S)
    out = {k: np.full(n, np.nan) for k in ("delta", "gamma", "vega", "theta")}
    ok = (
        np.isfinite(S) & np.isfinite(K) & np.isfinite(T) & np.isfinite(sigma)
        & (S > 0) & (K > 0) & (T > 0) & (sigma >= MIN_IV) & (sigma <= MAX_IV)
    )
    if not ok.any():
        return out
    s, k, t, sg, call = S[ok], K[ok], T[ok], sigma[ok], is_call[ok]
    sqrt_t = np.sqrt(t)
    d1 = (np.log(s / k) + (r + 0.5 * sg**2) * t) / (sg * sqrt_t)
    d2 = d1 - sg * sqrt_t
    pdf = np.exp(-0.5 * d1**2) / math.sqrt(2 * math.pi)
    disc = np.exp(-r * t)
    base_theta = -(s * pdf * sg) / (2 * sqrt_t)
    out["gamma"][ok] = pdf / (s * sg * sqrt_t)
    out["vega"][ok] = s * pdf * sqrt_t / 100.0
    out["delta"][ok] = np.where(call, ndtr(d1), ndtr(d1) - 1.0)
    out["theta"][ok] = np.where(
        call,
        base_theta - r * k * disc * ndtr(d2),
        base_theta + r * k * disc * ndtr(-d2),
    ) / 365.0
    return out


def add_greeks(df: pd.DataFrame, rate: float = DEFAULT_RATE) -> pd.DataFrame:
    """T é medido a partir do HORÁRIO DA COLETA (captured_at_utc), não de 'agora'.
    Assim, snapshots antigos e coletas fora do pregão recebem Greeks coerentes."""
    if df.empty:
        return df
    out = df.copy()
    if "captured_at_utc" in out.columns:
        cap = pd.to_datetime(out["captured_at_utc"], utc=True, format="ISO8601")
    else:
        cap = pd.Series(pd.Timestamp.now(tz="UTC"), index=out.index)
    cap_ny = cap.dt.tz_convert(TZ_NY).dt.tz_localize(None)
    # Expiração tratada aproximadamente às 16:00 NY; não modela settlement específico (AM/PM).
    expiry_dt = pd.to_datetime(out["expiration"], errors="coerce") + pd.Timedelta(hours=16)
    T = ((expiry_dt - cap_ny).dt.total_seconds() / (365.0 * 24 * 3600)).clip(lower=1 / (365 * 24 * 60))
    out["T_years"] = T
    g = bs_greeks_vec(
        _num(out, "underlying_price").to_numpy(float),
        _num(out, "strike").to_numpy(float),
        T.to_numpy(float),
        rate,
        _num(out, "implied_volatility").to_numpy(float),
        out["option_type"].astype(str).str.upper().eq("CALL").to_numpy(),
    )
    for k, v in g.items():
        out[k] = v
    return out


def aggregate_metrics(df: pd.DataFrame) -> dict[str, float]:
    if df.empty:
        return {}
    x = df.copy()
    for c in ["volume", "open_interest", "bid", "ask", "implied_volatility",
              "delta", "gamma", "underlying_price"]:
        x[c] = _num(x, c)
    mid_valid = valid_quote_mask(x)
    x["mid"] = (x["bid"] + x["ask"]) / 2
    x["premium_volume"] = np.where(mid_valid, x["mid"] * x["volume"] * 100, np.nan)
    x["delta_notional_proxy"] = x["delta"] * x["volume"] * 100 * x["underlying_price"]
    x["gamma_exposure_proxy"] = x["gamma"] * x["open_interest"] * 100 * (x["underlying_price"] ** 2) * 0.01

    calls = x[x.option_type == "CALL"]
    puts = x[x.option_type == "PUT"]
    call_vol, put_vol = calls["volume"].sum(min_count=1), puts["volume"].sum(min_count=1)
    call_oi, put_oi = calls["open_interest"].sum(min_count=1), puts["open_interest"].sum(min_count=1)
    # Delta × volume: equivalente long-option por volume, NÃO direção observada de negociação.
    call_delta, put_delta = calls["delta_notional_proxy"].sum(min_count=1), puts["delta_notional_proxy"].sum(min_count=1)
    gex_call, gex_put = calls["gamma_exposure_proxy"].sum(min_count=1), puts["gamma_exposure_proxy"].sum(min_count=1)

    def f(v: Any) -> float:
        return float(v) if pd.notna(v) else np.nan

    return {
        "call_volume": f(call_vol),
        "put_volume": f(put_vol),
        "put_call_volume": f(put_vol / call_vol) if pd.notna(call_vol) and call_vol > 0 else np.nan,
        "call_oi": f(call_oi),
        "put_oi": f(put_oi),
        "put_call_oi": f(put_oi / call_oi) if pd.notna(call_oi) and call_oi > 0 else np.nan,
        "call_premium_proxy": f(calls["premium_volume"].sum(min_count=1)),
        "put_premium_proxy": f(puts["premium_volume"].sum(min_count=1)),
        "volume_delta_proxy": f(call_delta + put_delta) if pd.notna(call_delta) and pd.notna(put_delta) else np.nan,
        "gex_call_proxy": f(gex_call),
        "gex_put_proxy": f(gex_put),
        "gex_net_proxy": f(gex_call - gex_put) if pd.notna(gex_call) and pd.notna(gex_put) else np.nan,
        "valid_quotes_pct": float(mid_valid.mean() * 100),
        "valid_iv_pct": float(valid_iv_mask(x).mean() * 100),
        "contracts": int(len(x)),
        "underlying_price": f(x["underlying_price"].median()),
    }


def compute_summary_row(raw: pd.DataFrame, rate: float) -> dict[str, Any]:
    g = add_greeks(raw, rate)
    m = aggregate_metrics(g)
    m["ticker"] = str(raw["ticker"].iloc[0])
    m["captured_at_utc"] = str(raw["captured_at_utc"].iloc[0])
    return m


def backfill_summary(rate: float = DEFAULT_RATE, max_groups: int = 500) -> int:
    """Gera resumo para snapshots antigos (bancos criados pela versão anterior)."""
    with db() as con:
        missing = pd.read_sql_query(
            """SELECT DISTINCT o.captured_at_utc AS ts, o.ticker AS ticker
               FROM option_snapshots o
               LEFT JOIN snapshot_summary s
                 ON s.captured_at_utc=o.captured_at_utc AND s.ticker=o.ticker
               WHERE s.ticker IS NULL
               ORDER BY o.captured_at_utc DESC LIMIT ?""",
            con, params=(max_groups,),
        )
    n = 0
    for ts, ticker in missing.itertuples(index=False):
        with db() as con:
            g = pd.read_sql_query(
                "SELECT * FROM option_snapshots WHERE captured_at_utc=? AND ticker=?",
                con, params=(ts, ticker),
            )
        if not g.empty:
            save_summary(compute_summary_row(g, rate))
            n += 1
    return n


# ============================================================
# REFERÊNCIA (SPY): ESTATÍSTICAS / ALINHAMENTO
# ============================================================
def rolling_z(s: pd.Series, window: int = 20) -> pd.Series:
    mu = s.shift(1).rolling(window, min_periods=window).mean()
    sd = s.shift(1).rolling(window, min_periods=window).std(ddof=1)
    return (s - mu) / sd.replace(0, np.nan)


def compute_ref_daily_stats(daily: pd.DataFrame) -> pd.DataFrame:
    if daily.empty:
        return pd.DataFrame()
    d = daily.copy()
    idx = pd.to_datetime(d.index)
    d.index = idx.tz_localize(None) if idx.tz is not None else idx
    d = d.sort_index()
    d["return_close_close"] = d["Close"].pct_change()
    d["range_points"] = d["High"] - d["Low"]
    d["range_pct"] = d["range_points"] / d["Low"].replace(0, np.nan)
    d["return_z20"] = rolling_z(d["return_close_close"], 20)
    d["range_z20"] = rolling_z(d["range_pct"], 20)
    return d


def ref_intraday_features(intraday: pd.DataFrame) -> pd.DataFrame:
    if intraday.empty:
        return pd.DataFrame()
    d = intraday.copy()
    idx = pd.to_datetime(d.index)
    d.index = idx.tz_localize("UTC").tz_convert(TZ_NY) if idx.tz is None else idx.tz_convert(TZ_NY)
    d = d.sort_index()
    d["date"] = d.index.date
    rows = []
    for date, day in d.groupby("date"):
        day = day.between_time(RTH_START, RTH_END, inclusive="left")
        if day.empty:
            continue
        opening = safe_float(day["Open"].iloc[0])
        close = safe_float(day["Close"].iloc[-1])
        high, low = safe_float(day["High"].max()), safe_float(day["Low"].min())
        # Primeiros 30 min = exatamente as 6 primeiras barras de 5 min (09:30–09:55).
        first30 = day.iloc[:6]
        r30 = np.nan
        c30 = safe_float(first30["Close"].iloc[-1]) if len(first30) == 6 else None
        if c30 is not None and opening:
            r30 = c30 / opening - 1
        ok = opening and close is not None
        rows.append({
            "date": pd.Timestamp(date),
            "rth_open": opening,
            "rth_close": close,
            "rth_high": high,
            "rth_low": low,
            "rth_return": close / opening - 1 if ok else np.nan,
            "rth_range": high - low if high is not None and low is not None else np.nan,
            "first30_return": r30,
            "bars": len(day),
            "sessao_completa": len(day) >= 78,
        })
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()


# ============================================================
# COLLECTION
# ============================================================
@st.cache_resource
def get_collection_lock() -> threading.Lock:
    return threading.Lock()


def is_rth_now() -> bool:
    """Seg–sex 09:30–16:00 NY. Feriados da bolsa NÃO são tratados."""
    now = pd.Timestamp.now(tz=TZ_NY)
    if now.weekday() >= 5:
        return False
    minutes = now.hour * 60 + now.minute
    return 9 * 60 + 30 <= minutes < 16 * 60


def seconds_since_last_capture() -> float | None:
    with db() as con:
        row = con.execute("SELECT MAX(captured_at_utc) FROM option_snapshots").fetchone()
    if not row or not row[0]:
        return None
    last = pd.Timestamp(row[0])
    if last.tzinfo is None:
        last = last.tz_localize("UTC")
    return (pd.Timestamp.now(tz="UTC") - last).total_seconds()


def run_collection(max_expirations: int, rate: float) -> tuple[dict, list[str]]:
    status: dict[str, dict] = {}
    warnings: list[str] = []
    capture = datetime.now(timezone.utc).isoformat(timespec="seconds")  # mesmo carimbo p/ todos os ativos
    for ticker in TICKERS:
        df, warn = fetch_options_snapshot(ticker, capture, max_expirations)
        warnings.extend(warn)
        if not df.empty:
            n = save_option_rows(df)
            save_summary(compute_summary_row(df, rate))
            status[ticker] = {"contracts_saved": n, "expirations": int(df["expiration"].nunique())}
        else:
            status[ticker] = {"contracts_saved": 0, "expirations": 0}

    intraday, daily, ref_warn = fetch_ref_data()
    warnings.extend(ref_warn)
    if not intraday.empty:
        save_ref_intraday(intraday)
    if not daily.empty:
        save_ref_daily(daily)
    return status, warnings


def maybe_collect(max_exp: int, rate: float, force: bool) -> tuple[dict, list[str]] | None:
    """Uma coleta por vez no processo; coleta automática é descartada se outra sessão
    já coletou há menos de MIN_GAP_SECONDS (evita snapshots duplicados por aba aberta)."""
    with get_collection_lock():
        if not force:
            age = seconds_since_last_capture()
            if age is not None and age < MIN_GAP_SECONDS:
                return None
        return run_collection(max_exp, rate)


@st.cache_resource
def _backfill_once() -> int:
    return backfill_summary()


# ============================================================
# UI
# ============================================================
init_db()
with st.spinner("Verificando snapshots antigos..."):
    _backfill_once()

st.title("📊 Options Sentiment | SPY + QQQ")
st.caption(
    "Yahoo Finance / yfinance · snapshots a cada 5 minutos · "
    "SQLite local · Greeks aproximados por Black–Scholes"
)

with st.sidebar:
    st.header("Configurações")
    max_exp = st.slider("Vencimentos por ativo", 1, 20, 8)
    risk_free = st.number_input(
        "Taxa livre de risco anual", min_value=0.0, max_value=0.20,
        value=DEFAULT_RATE, step=0.005, format="%.3f",
    )
    st.caption("Taxa em formato decimal: 0,04 = 4% a.a.")
    auto_refresh = st.checkbox("Atualização automática a cada 5 minutos", value=True)
    only_rth = st.checkbox("Coletar automaticamente só durante o pregão (seg–sex 09:30–16:00 NY)", value=True)
    collect_now = st.button("Coletar agora", type="primary", **_stretch(st.button))
    st.divider()
    st.caption(f"Banco local: {DB_PATH.name}")
    st.caption("Ativo de referência: SPY (Yahoo, diário ajustado por dividendos)")

# O autorefresh roda NO NAVEGADOR: a aba precisa ficar aberta para a coleta automática ocorrer.
if auto_refresh:
    try:
        from streamlit_autorefresh import st_autorefresh
        st_autorefresh(interval=REFRESH_SECONDS * 1000, key="options_refresh")
    except ImportError:
        st.warning("Instale streamlit-autorefresh para habilitar a atualização automática. "
                   "O botão Coletar agora continua disponível.")
        auto_refresh = False

result = None
if collect_now:
    with st.spinner("Coletando cadeias de opções e dados do SPY..."):
        result = maybe_collect(max_exp, risk_free, force=True)
elif auto_refresh and (not only_rth or is_rth_now()):
    with st.spinner("Atualização automática: coletando dados..."):
        result = maybe_collect(max_exp, risk_free, force=False)

if result is not None:
    st.session_state["last_status"], st.session_state["last_warnings"] = result
    if any(v["contracts_saved"] > 0 for v in result[0].values()):
        if collect_now:
            st.success("Coleta concluída. Os dados retornados foram armazenados.")
    else:
        st.error("Nenhum contrato foi salvo. Veja os avisos abaixo (Yahoo pode ter limitado a consulta).")

status = st.session_state.get("last_status", {})
warnings = st.session_state.get("last_warnings", [])
if status:
    st.write("**Última coleta desta sessão:**", status)
for w in warnings:
    st.warning(w)

summaries = {t: load_summary(t) for t in TICKERS}

if all(s.empty for s in summaries.values()):
    st.info("Ainda não existem snapshots no banco. Clique em **Coletar agora** para iniciar.")
else:
    # -------------------------------------------------------
    st.subheader("1. Sentimento e estrutura atual")
    cols = st.columns(len(TICKERS) * 2)
    for i, t in enumerate(TICKERS):
        s = summaries[t]
        if s.empty:
            continue
        r = s.iloc[-1]
        with cols[i * 2]:
            st.metric(f"{t} Put/Call Volume", f'{r["put_call_volume"]:.3f}' if pd.notna(r["put_call_volume"]) else "N/D")
            st.metric(f"{t} Put Volume", f'{r["put_volume"]:,.0f}' if pd.notna(r["put_volume"]) else "N/D")
        with cols[i * 2 + 1]:
            st.metric(f"{t} Put/Call OI", f'{r["put_call_oi"]:.3f}' if pd.notna(r["put_call_oi"]) else "N/D")
            st.metric(f"{t} Call Volume", f'{r["call_volume"]:,.0f}' if pd.notna(r["call_volume"]) else "N/D")
        st.caption(f'{t}: snapshot de {r["captured_at_utc"].tz_convert(TZ_NY):%Y-%m-%d %H:%M} (NY)')

    st.caption(
        "Interpretação: PCR > 1 significa volume de PUT superior ao de CALL no snapshot. "
        "Não identifica compra/venda agressora nem abertura/fechamento de posições."
    )

    # -------------------------------------------------------
    st.subheader("2. Greeks e exposição aproximada")
    chains = [load_latest_chain(t) for t in TICKERS]
    chains = [c for c in chains if not c.empty]
    if chains:
        gv = add_greeks(pd.concat(chains, ignore_index=True), risk_free)
        for c in ["volume", "open_interest", "bid", "ask", "underlying_price", "strike"]:
            gv[c] = _num(gv, c)
        gv["gamma_exposure_proxy"] = gv["gamma"] * gv["open_interest"] * 100 * gv["underlying_price"] ** 2 * 0.01
        # Convenção do GEX líquido (calls − puts): puts entram com sinal negativo no gráfico.
        gv["gex_signed"] = np.where(gv["option_type"] == "PUT", -gv["gamma_exposure_proxy"], gv["gamma_exposure_proxy"])
        gv["delta_volume_proxy"] = gv["delta"] * gv["volume"] * 100 * gv["underlying_price"]

        window = st.slider("Janela de strikes no gráfico (± % do preço)", 2, 30, 8)
        spot = gv.groupby("ticker")["underlying_price"].transform("median")
        in_win = (gv["strike"] / spot - 1).abs() <= window / 100

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Gamma por strike — proxy baseado em OI (puts negativas)**")
            gex = (gv[in_win].groupby(["ticker", "option_type", "strike"], as_index=False)["gex_signed"].sum())
            if not gex.empty:
                fig = px.bar(gex, x="strike", y="gex_signed", color="option_type",
                             facet_row="ticker", barmode="relative")
                st.plotly_chart(fig, key="gex_chart", **_stretch(st.plotly_chart))
        with c2:
            st.markdown("**Delta × volume — proxy não direcional de agressor**")
            dlt = gv.groupby(["ticker", "option_type"], as_index=False)["delta_volume_proxy"].sum()
            fig2 = px.bar(dlt, x="ticker", y="delta_volume_proxy", color="option_type", barmode="group")
            st.plotly_chart(fig2, key="delta_chart", **_stretch(st.plotly_chart))

        st.dataframe(
            gv[["ticker", "expiration", "option_type", "strike", "volume", "open_interest",
                "implied_volatility", "delta", "gamma", "vega", "theta", "data_quality"]]
            .sort_values(["ticker", "expiration", "option_type", "strike"]),
            hide_index=True, **_stretch(st.dataframe),
        )

    # -------------------------------------------------------
    st.subheader("3. Histórico dos snapshots")
    for ticker in TICKERS:
        s = summaries[ticker].copy()
        if s.empty:
            continue
        s["captured_at_local"] = s["captured_at_utc"].dt.tz_convert(TZ_NY)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s["captured_at_local"], y=s["put_call_volume"],
                                 mode="lines+markers", name="Put/Call Volume"))
        fig.update_layout(title=f"{ticker} — evolução do Put/Call Volume Ratio",
                          xaxis_title="Horário Nova York", yaxis_title="Ratio")
        st.plotly_chart(fig, key=f"hist_{ticker}", **_stretch(st.plotly_chart))
        st.dataframe(
            s[["captured_at_local", "put_volume", "call_volume", "put_call_volume",
               "put_call_oi", "gex_net_proxy", "valid_quotes_pct", "valid_iv_pct", "contracts"]]
            .sort_values("captured_at_local", ascending=False).head(200),
            hide_index=True, **_stretch(st.dataframe),
        )

    # -------------------------------------------------------
    st.subheader("4. Estatística do SPY")
    ref_daily = load_ref_daily()
    ref_intraday = load_ref_intraday(7)
    ref_stats = pd.DataFrame()
    if not ref_daily.empty:
        ref_stats = compute_ref_daily_stats(ref_daily.rename(columns=OHLC_MAP))
        a, b, c = st.columns(3)
        last = ref_stats.iloc[-1]
        a.metric("SPY retorno diário", f'{last["return_close_close"]:.3%}' if pd.notna(last["return_close_close"]) else "N/D")
        b.metric("SPY Z retorno (20)", f'{last["return_z20"]:.2f}' if pd.notna(last["return_z20"]) else "N/D")
        c.metric("SPY Z amplitude (20)", f'{last["range_z20"]:.2f}' if pd.notna(last["range_z20"]) else "N/D")
        st.caption("A última barra diária pode estar parcial durante o pregão.")
        st.line_chart(ref_stats[["return_z20", "range_z20"]])
    else:
        st.info("Histórico diário do SPY ainda indisponível.")

    if not ref_intraday.empty:
        st.markdown("**Resumo intradiário RTH do SPY**")
        feats = ref_intraday_features(ref_intraday.rename(columns=OHLC_MAP))
        if not feats.empty:
            st.dataframe(feats.sort_index(ascending=False), **_stretch(st.dataframe))
        st.caption("Retorno dos primeiros 30 min usa as 6 primeiras barras de 5 min da RTH (só calculado se as 6 existirem). "
                   "Dias com 'sessao_completa' = False (menos de 78 barras) são incompletos, meio período ou têm lacunas do Yahoo.")

    # -------------------------------------------------------
    st.markdown("**Associação exploratória: snapshot diário de opções → retorno do SPY no pregão seguinte**")
    st.caption("Teste descritivo, não prova de causalidade. Retorno close-to-close do SPY (ajustado por dividendos) "
               "no pregão seguinte ao snapshot. Com amostra pequena e vários recortes, correlações aparecem por acaso.")
    late_only = st.checkbox("Usar apenas snapshots a partir das 15:00 NY (reduz viés de horário)", value=True)
    if not ref_stats.empty and any(not s.empty for s in summaries.values()):
        today = pd.Timestamp.now(tz=TZ_NY).tz_localize(None).normalize()
        daily_ref = ref_stats.copy()
        daily_ref.index = pd.to_datetime(daily_ref.index).normalize()
        daily_ref = daily_ref[daily_ref.index < today]  # exclui barra parcial de hoje
        daily_ref["ref_next_day_return"] = daily_ref["return_close_close"].shift(-1)

        for ticker in TICKERS:
            s = summaries[ticker].copy()
            if s.empty:
                continue
            ny = s["captured_at_utc"].dt.tz_convert(TZ_NY)
            s["date_ny"] = ny.dt.tz_localize(None).dt.normalize()
            if late_only:
                s = s[(ny.dt.hour >= 15) & (ny.dt.hour * 60 + ny.dt.minute <= 16 * 60 + 15)]
            opt_day = s.sort_values("captured_at_utc").groupby("date_ny", as_index=False).tail(1).copy()
            if opt_day.empty:
                st.info(f"{ticker}: sem snapshots que atendam ao filtro.")
                continue
            # Z-score DIÁRIO (20 sessões) — o z calculado sobre snapshots de 5 min não era 'z20 de dias'.
            opt_day["pcr_z20"] = rolling_z(opt_day["put_call_volume"].reset_index(drop=True), 20).to_numpy()
            merged = opt_day.merge(
                daily_ref[["ref_next_day_return"]], left_on="date_ny", right_index=True, how="inner"
            ).dropna(subset=["put_call_volume", "ref_next_day_return"])
            st.write(f"**{ticker}: {len(merged)} sessões alinhadas**")
            if len(merged) >= MIN_SESSIONS_FOR_STATS:
                rho, pval = spearmanr(merged["put_call_volume"], merged["ref_next_day_return"])
                st.metric(f"{ticker} Spearman(PCR volume, SPY retorno seguinte)",
                          f"{rho:.3f} (p={pval:.3f})" if np.isfinite(rho) else "N/D")
                st.dataframe(
                    merged[["date_ny", "captured_at_utc", "put_call_volume", "pcr_z20", "ref_next_day_return"]].tail(30),
                    hide_index=True, **_stretch(st.dataframe),
                )
            else:
                st.info(f"{ticker}: {len(merged)} sessões; mínimo de {MIN_SESSIONS_FOR_STATS} para exibir correlação "
                        "(com n pequeno o Spearman é essencialmente ruído).")

    # -------------------------------------------------------
    st.subheader("5. Qualidade dos dados")
    if chains:
        qc = gv.copy()
        qc["valid_quote"] = valid_quote_mask(qc)
        qc["valid_iv"] = valid_iv_mask(qc)
        qc["valid_volume"] = qc["volume"].ge(0)
        qc_summary = qc.groupby(["ticker", "option_type"]).agg(
            contratos=("contract_symbol", "count"),
            cotacoes_bid_ask_validas=("valid_quote", "mean"),
            IV_validas=("valid_iv", "mean"),
            volume_valido=("valid_volume", "mean"),
        ).reset_index()
        for c in ["cotacoes_bid_ask_validas", "IV_validas", "volume_valido"]:
            qc_summary[c] = (qc_summary[c] * 100).round(1)
        st.dataframe(qc_summary, hide_index=True, **_stretch(st.dataframe))
        st.caption(f"Contratos com cotação inválida ou IV fora de [{MIN_IV}, {MAX_IV}] permanecem no banco, "
                   "mas são sinalizados e ficam sem Greeks.")

    # -------------------------------------------------------
    st.subheader("6. Exportação")
    all_summary = pd.concat([s for s in summaries.values() if not s.empty], ignore_index=True)
    st.download_button("Baixar resumo dos snapshots (CSV)", all_summary.to_csv(index=False).encode("utf-8"),
                       file_name="options_snapshot_summary_spy_qqq.csv", mime="text/csv", key="dl_summary")
    if chains:
        st.download_button("Baixar última cadeia coletada (CSV)",
                           pd.concat(chains, ignore_index=True).to_csv(index=False).encode("utf-8"),
                           file_name="options_latest_chain_spy_qqq.csv", mime="text/csv", key="dl_chain")
    st.caption("O histórico bruto completo fica na tabela option_snapshots do arquivo SQLite.")

st.divider()
st.caption(
    "Limitações: Yahoo Finance não é feed profissional garantido; opções podem ter atraso, "
    "campos ausentes ou limites de consulta. OI é atualizado tipicamente com defasagem. "
    "Greeks são aproximações Black–Scholes "
    "(sem dividendos) e GEX não incorpora o lado real de cada posição."
)
