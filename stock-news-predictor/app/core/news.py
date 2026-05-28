from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

import feedparser


@dataclass(frozen=True)
class NewsItem:
    title: str
    url: str
    published_utc: datetime | None
    source: str


def _parse_datetime(entry) -> datetime | None:
    # feedparser returns either `published_parsed` or `updated_parsed` (time.struct_time)
    t = getattr(entry, "published_parsed", None) or getattr(entry, "updated_parsed", None)
    if not t:
        return None
    return datetime(*t[:6], tzinfo=timezone.utc)


def _rss_urls_for_ticker(ticker: str) -> list[tuple[str, str]]:
    # Public RSS sources (no API keys). Coverage varies by ticker.
    sym = ticker.upper()
    return [
        ("Google News", f"https://news.google.com/rss/search?q={sym}%20stock%20when%3A7d&hl=en-US&gl=US&ceid=US:en"),
        ("Yahoo Finance", f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={sym}&region=US&lang=en-US"),
    ]


def fetch_news(ticker: str, max_items: int = 20) -> list[NewsItem]:
    items: list[NewsItem] = []
    seen_urls: set[str] = set()
    for source, url in _rss_urls_for_ticker(ticker):
        feed = feedparser.parse(url)
        for e in feed.entries or []:
            link = getattr(e, "link", "") or ""
            title = getattr(e, "title", "") or ""
            if not title or not link:
                continue
            if link in seen_urls:
                continue
            seen_urls.add(link)
            items.append(
                NewsItem(
                    title=title.strip(),
                    url=link,
                    published_utc=_parse_datetime(e),
                    source=source,
                )
            )
    # Sort newest first when possible
    def key(x: NewsItem):
        return x.published_utc or datetime(1970, 1, 1, tzinfo=timezone.utc)

    items.sort(key=key, reverse=True)
    return items[:max_items]


def headlines(items: Iterable[NewsItem]) -> list[str]:
    return [i.title for i in items]

