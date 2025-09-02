import os
import time
import datetime as dt
from typing import List, Optional

import requests
import pandas as pd


def _iso(dt_obj: dt.datetime) -> str:
    return dt_obj.replace(microsecond=0).isoformat()


def fetch_newsapi(query: str, from_dt: dt.datetime, to_dt: dt.datetime, page_size: int = 100, max_pages: int = 2) -> pd.DataFrame:
    api_key = os.getenv("NEWSAPI_KEY")
    if not api_key:
        raise RuntimeError("NEWSAPI_KEY is not set")
    url = "https://newsapi.org/v2/everything"
    records = []
    for page in range(1, max_pages + 1):
        params = {
            "q": query,
            "from": _iso(from_dt),
            "to": _iso(to_dt),
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": page_size,
            "page": page,
            "apiKey": api_key,
        }
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        articles = data.get("articles", [])
        for a in articles:
            records.append({
                "source": "newsapi",
                "query": query,
                "title": a.get("title"),
                "description": a.get("description"),
                "content": a.get("content"),
                "url": a.get("url"),
                "author": a.get("author"),
                "published_at": a.get("publishedAt"),
            })
        if len(articles) < page_size:
            break
        time.sleep(0.5)
    return pd.DataFrame.from_records(records)


def fetch_yahoo_finance_news(ticker: str) -> pd.DataFrame:
    # Try yfinance news endpoint first; fall back to RSS
    import yfinance as yf  # type: ignore
    import feedparser  # type: ignore

    records = []
    try:
        t = yf.Ticker(ticker)
        for n in t.news or []:
            records.append({
                "source": "yfinance",
                "query": ticker,
                "title": n.get("title"),
                "description": n.get("summary", None),
                "content": None,
                "url": n.get("link"),
                "author": None,
                "published_at": pd.to_datetime(n.get("providerPublishTime", None), unit="s", errors="coerce") if n.get("providerPublishTime") else None,
            })
    except Exception:
        pass

    if not records:
        rss_url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
        feed = feedparser.parse(rss_url)
        for e in feed.entries:
            records.append({
                "source": "yahoo_rss",
                "query": ticker,
                "title": e.get("title"),
                "description": e.get("summary"),
                "content": None,
                "url": e.get("link"),
                "author": getattr(e, "author", None),
                "published_at": getattr(e, "published", None),
            })
    return pd.DataFrame.from_records(records)


def deduplicate_news(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return (df.drop_duplicates(subset=["url"]).reset_index(drop=True))


def collect_news(queries: List[str], from_dt: Optional[dt.datetime] = None, to_dt: Optional[dt.datetime] = None) -> pd.DataFrame:
    if to_dt is None:
        to_dt = dt.datetime.utcnow()
    if from_dt is None:
        from_dt = to_dt - dt.timedelta(days=3)

    frames = []
    for q in queries:
        # Attempt both sources and combine
        try:
            frames.append(fetch_newsapi(q, from_dt, to_dt))
        except Exception:
            pass
        try:
            frames.append(fetch_yahoo_finance_news(q))
        except Exception:
            pass
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["source","query","title","description","content","url","author","published_at"])
    combined = deduplicate_news(combined)
    # Normalize time
    if not combined.empty:
        combined["PUBLISHED_AT"] = pd.to_datetime(combined["published_at"], errors="coerce")
        combined.drop(columns=["published_at"], inplace=True)
        # uppercase columns for Snowflake convention
        combined.rename(columns={c: c.upper() for c in combined.columns}, inplace=True)
    return combined


