from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class SentimentResult:
    label: str  # positive/neutral/negative
    score: float  # model confidence


def score_headlines(texts: Iterable[str], limit: int = 20) -> list[SentimentResult]:
    """
    Fast fallback sentiment scorer (no torch/transformers required).

    Uses a small finance-oriented wordlist approach so the app runs quickly on
    Windows without heavyweight ML dependencies.
    """
    xs = [t.strip() for t in texts if t and t.strip()]
    xs = xs[:limit]
    if not xs:
        return []

    pos_words = {
        "beat",
        "beats",
        "surge",
        "surges",
        "soar",
        "soars",
        "record",
        "upgrade",
        "upgrades",
        "profit",
        "profits",
        "growth",
        "grows",
        "strong",
        "bull",
        "bullish",
        "rally",
        "rallies",
        "rebound",
        "raises",
        "raise",
        "guidance raised",
        "buyback",
        "dividend",
        "approval",
        "contract",
        "partnership",
    }
    neg_words = {
        "miss",
        "misses",
        "drop",
        "drops",
        "plunge",
        "plunges",
        "downgrade",
        "downgrades",
        "loss",
        "losses",
        "weak",
        "bear",
        "bearish",
        "lawsuit",
        "probe",
        "investigation",
        "fraud",
        "warning",
        "guidance cut",
        "recall",
        "bankruptcy",
        "default",
        "selloff",
    }

    results: list[SentimentResult] = []
    for t in xs:
        s = t.lower()
        p = sum(1 for w in pos_words if w in s)
        n = sum(1 for w in neg_words if w in s)
        if p == 0 and n == 0:
            results.append(SentimentResult(label="neutral", score=0.55))
            continue
        if p > n:
            conf = min(0.95, 0.60 + 0.10 * (p - n))
            results.append(SentimentResult(label="positive", score=float(conf)))
        elif n > p:
            conf = min(0.95, 0.60 + 0.10 * (n - p))
            results.append(SentimentResult(label="negative", score=float(conf)))
        else:
            results.append(SentimentResult(label="neutral", score=0.60))
    return results


def aggregate_sentiment(results: list[SentimentResult]) -> dict:
    if not results:
        return {"sentiment_score": 0.0, "pos": 0, "neu": 0, "neg": 0}

    # Convert to signed score in [-1, 1] using confidence weights.
    pos = neu = neg = 0
    total = 0.0
    for r in results:
        if r.label.startswith("pos"):
            pos += 1
            total += r.score
        elif r.label.startswith("neg"):
            neg += 1
            total -= r.score
        else:
            neu += 1
            total += 0.0
    denom = max(1, len(results))
    return {"sentiment_score": float(total / denom), "pos": pos, "neu": neu, "neg": neg}

