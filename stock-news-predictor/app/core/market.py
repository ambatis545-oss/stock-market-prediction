from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf


@dataclass(frozen=True)
class MarketSnapshot:
    ticker: str
    asof_utc: datetime
    last_price: float
    day_change_pct: float | None
    volatility_20d_annualized: float | None
    rsi_14: float | None
    macd: float | None
    macd_signal: float | None


def _rsi(close: pd.Series, period: int = 14) -> float | None:
    close = close.dropna()
    if len(close) < period + 1:
        return None
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    val = 100 - (100 / (1 + rs))
    out = float(val.iloc[-1])
    return out if math.isfinite(out) else None


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[float | None, float | None]:
    close = close.dropna()
    if len(close) < slow + signal + 5:
        return (None, None)
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()
    m = float(macd.iloc[-1])
    s = float(macd_signal.iloc[-1])
    if not (math.isfinite(m) and math.isfinite(s)):
        return (None, None)
    return (m, s)


def _vol_annualized(close: pd.Series, window: int = 20) -> float | None:
    close = close.dropna()
    if len(close) < window + 1:
        return None
    rets = close.pct_change().dropna()
    vol = float(rets.tail(window).std(ddof=1)) * math.sqrt(252)
    return vol if math.isfinite(vol) else None


def fetch_market_snapshot(ticker: str) -> tuple[MarketSnapshot, pd.DataFrame]:
    """
    Returns (snapshot, history_df).
    history_df has DatetimeIndex and columns: Open/High/Low/Close/Volume.
    """
    t = yf.Ticker(ticker)
    hist = t.history(period="6mo", interval="1d", auto_adjust=True)
    if hist is None or hist.empty:
        raise ValueError(f"No market data returned for ticker '{ticker}'.")

    close = hist["Close"]
    last = float(close.iloc[-1])

    day_change_pct = None
    if len(close) >= 2 and float(close.iloc[-2]) != 0:
        day_change_pct = (last / float(close.iloc[-2]) - 1.0) * 100.0

    rsi_14 = _rsi(close, 14)
    macd, macd_sig = _macd(close)
    vol = _vol_annualized(close, 20)

    snapshot = MarketSnapshot(
        ticker=ticker.upper(),
        asof_utc=datetime.now(timezone.utc),
        last_price=last,
        day_change_pct=day_change_pct,
        volatility_20d_annualized=vol,
        rsi_14=rsi_14,
        macd=macd,
        macd_signal=macd_sig,
    )
    return snapshot, hist

