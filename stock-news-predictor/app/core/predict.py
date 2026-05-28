from __future__ import annotations

import math
from dataclasses import dataclass

from core.market import MarketSnapshot


@dataclass(frozen=True)
class Prediction:
    label: str  # bullish / neutral / bearish
    confidence: float  # 0..1
    score: float  # signed score (roughly -1..+1)
    rationale: list[str]


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def predict(snapshot: MarketSnapshot, sentiment_score: float) -> Prediction:
    """
    Prototype rule-based predictor.

    Inputs:
    - sentiment_score: roughly [-1, +1]
    """
    score = 0.0
    rationale: list[str] = []

    # News sentiment (dominant signal)
    score += 0.65 * _clip(sentiment_score, -1.0, 1.0)
    if sentiment_score > 0.15:
        rationale.append("Recent headlines skew positive.")
    elif sentiment_score < -0.15:
        rationale.append("Recent headlines skew negative.")
    else:
        rationale.append("Headlines look mixed/neutral.")

    # RSI (mean reversion-ish)
    if snapshot.rsi_14 is not None:
        if snapshot.rsi_14 < 30:
            score += 0.15
            rationale.append("RSI indicates oversold conditions.")
        elif snapshot.rsi_14 > 70:
            score -= 0.15
            rationale.append("RSI indicates overbought conditions.")

    # MACD momentum
    if snapshot.macd is not None and snapshot.macd_signal is not None:
        if snapshot.macd > snapshot.macd_signal:
            score += 0.10
            rationale.append("MACD suggests positive momentum.")
        else:
            score -= 0.10
            rationale.append("MACD suggests weakening momentum.")

    # Today's move (small weight)
    if snapshot.day_change_pct is not None and math.isfinite(snapshot.day_change_pct):
        score += 0.02 * _clip(snapshot.day_change_pct / 2.0, -1.0, 1.0)

    score = _clip(score, -1.0, 1.0)

    if score >= 0.20:
        label = "bullish"
    elif score <= -0.20:
        label = "bearish"
    else:
        label = "neutral"

    # Confidence is higher when |score| is bigger; reduced when volatility is high
    base_conf = 0.45 + 0.45 * abs(score)  # 0.45..0.90
    if snapshot.volatility_20d_annualized is not None:
        # Penalize above ~35% annualized
        vol_penalty = _clip((snapshot.volatility_20d_annualized - 0.35) / 0.65, 0.0, 0.35)
        base_conf *= (1.0 - vol_penalty)
    confidence = _clip(base_conf, 0.10, 0.95)

    return Prediction(label=label, confidence=float(confidence), score=float(score), rationale=rationale)
