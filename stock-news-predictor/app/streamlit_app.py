from __future__ import annotations

from datetime import timezone

import pandas as pd
import streamlit as st

from core.market import fetch_market_snapshot
from core.news import fetch_news
from core.predict import predict
from core.sentiment import aggregate_sentiment, score_headlines


st.set_page_config(page_title="Stock News Predictor", layout="wide")

st.title("Stock predictor (news + market condition)")
st.caption("Prototype signal only. Not financial advice.")

with st.sidebar:
    st.header("Inputs")
    ticker = st.text_input("Ticker", value="AAPL", help="Example: AAPL, TSLA, MSFT").strip().upper()
    max_news = st.slider("Max news headlines", min_value=5, max_value=30, value=15, step=1)
    run = st.button("Run prediction", type="primary")

if not run:
    st.info("Enter a ticker and click **Run prediction**.")
    st.stop()

if not ticker or any(c.isspace() for c in ticker):
    st.error("Please enter a valid ticker (no spaces).")
    st.stop()


@st.cache_data(ttl=60 * 10, show_spinner=False)
def _cached_market(t: str):
    return fetch_market_snapshot(t)


@st.cache_data(ttl=60 * 10, show_spinner=False)
def _cached_news(t: str, n: int):
    return fetch_news(t, max_items=n)


@st.cache_resource(show_spinner=False)
def _warm_sentiment_model():
    return True


with st.spinner("Fetching market data..."):
    try:
        snapshot, hist = _cached_market(ticker)
    except Exception as e:
        st.error(f"Market data error: {e}")
        st.stop()

_warm_sentiment_model()

with st.spinner("Fetching news..."):
    items = _cached_news(ticker, int(max_news))

with st.spinner("Scoring news sentiment..."):
    sent_results = score_headlines([i.title for i in items], limit=int(max_news))
    sent_agg = aggregate_sentiment(sent_results)

pred = predict(snapshot, float(sent_agg["sentiment_score"]))

left, right = st.columns([1.1, 1.0], gap="large")

with left:
    st.subheader("Prediction")
    st.metric("Signal", pred.label.upper(), help="bullish / neutral / bearish")
    st.metric("Confidence", f"{pred.confidence:.0%}")
    st.metric("Score", f"{pred.score:+.2f}", help="Signed score used to map into bullish/neutral/bearish.")

    st.subheader("Why")
    for r in pred.rationale[:6]:
        st.write(f"- {r}")

    st.subheader("Market snapshot")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Last price", f"{snapshot.last_price:,.2f}")
    if snapshot.day_change_pct is not None:
        c2.metric("1D change", f"{snapshot.day_change_pct:+.2f}%")
    else:
        c2.metric("1D change", "n/a")
    c3.metric("RSI(14)", f"{snapshot.rsi_14:.1f}" if snapshot.rsi_14 is not None else "n/a")
    c4.metric(
        "Vol (20d, ann.)",
        f"{snapshot.volatility_20d_annualized:.0%}" if snapshot.volatility_20d_annualized is not None else "n/a",
    )

    st.caption(f"As of {snapshot.asof_utc.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")

    st.subheader("Price (6 months)")
    chart_df = hist[["Close"]].copy()
    chart_df.index = pd.to_datetime(chart_df.index)
    st.line_chart(chart_df, height=260)

with right:
    st.subheader("News sentiment (headlines)")
    st.write(
        f"Sentiment score: **{float(sent_agg['sentiment_score']):+.2f}**  "
        f"(pos: {sent_agg['pos']}, neu: {sent_agg['neu']}, neg: {sent_agg['neg']})"
    )

    if not items:
        st.warning("No RSS headlines found for this ticker right now.")
    else:
        for i, n in enumerate(items[: int(max_news)], start=1):
            ts = n.published_utc.strftime("%Y-%m-%d") if n.published_utc else "date?"
            st.markdown(f"**{i}.** {n.title}  \n`{n.source}` - {ts} - [open]({n.url})")
