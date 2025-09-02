import os
import argparse
import datetime as dt

import pandas as pd
import snowflake.connector
from snowflake.connector.pandas_tools import write_pandas

from news_collect import collect_news
from sentiment import FinSentiment


def get_env(name: str) -> str:
    v = os.getenv(name)
    if not v:
        raise RuntimeError(f"Missing env var {name}")
    return v


def get_connection():
    return snowflake.connector.connect(
        account=get_env("SNOWFLAKE_ACCOUNT"),
        user=get_env("SNOWFLAKE_USER"),
        password=get_env("SNOWFLAKE_PASSWORD"),
        warehouse=get_env("SNOWFLAKE_WAREHOUSE"),
        database=get_env("SNOWFLAKE_DATABASE"),
        schema=get_env("SNOWFLAKE_SCHEMA"),
        role=os.getenv("SNOWFLAKE_ROLE"),
    )


def ensure_tables(conn):
    cur = conn.cursor()
    try:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS NEWS_RAW (
                SOURCE VARCHAR,
                QUERY VARCHAR,
                TITLE VARCHAR,
                DESCRIPTION VARCHAR,
                CONTENT VARCHAR,
                URL VARCHAR,
                AUTHOR VARCHAR,
                PUBLISHED_AT TIMESTAMP_NTZ
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS NEWS_SENTIMENT (
                SOURCE VARCHAR,
                QUERY VARCHAR,
                TITLE VARCHAR,
                DESCRIPTION VARCHAR,
                CONTENT VARCHAR,
                URL VARCHAR,
                AUTHOR VARCHAR,
                PUBLISHED_AT TIMESTAMP_NTZ,
                SENTIMENT_LABEL VARCHAR,
                FINBERT_POS FLOAT,
                FINBERT_NEG FLOAT,
                FINBERT_NEU FLOAT,
                VADER_COMPOUND FLOAT,
                INGESTED_AT TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
            )
            """
        )
    finally:
        cur.close()


def main():
    parser = argparse.ArgumentParser(description="ETL: Collect news, score sentiment, load to Snowflake")
    parser.add_argument("--tickers", required=True, help="Comma-separated tickers/queries e.g. AAPL,MSFT")
    parser.add_argument("--days", type=int, default=3, help="Lookback days for NewsAPI")
    parser.add_argument("--local-news-file", help="Optional CSV file with columns: source,query,title,description,content,url,author,published_at")
    args = parser.parse_args()

    to_dt = dt.datetime.utcnow()
    from_dt = to_dt - dt.timedelta(days=args.days)
    queries = [t.strip() for t in args.tickers.split(",") if t.strip()]

    news_df = collect_news(queries, from_dt=from_dt, to_dt=to_dt)
    if (news_df is None or news_df.empty) and args.local_news_file:
        news_df = pd.read_csv(args.local_news_file)
        # Normalize to expected schema
        if "PUBLISHED_AT" not in news_df.columns and "published_at" in news_df.columns:
            news_df["PUBLISHED_AT"] = pd.to_datetime(news_df["published_at"], errors="coerce")
            news_df.drop(columns=["published_at"], inplace=True)
        # Uppercase
        news_df.rename(columns={c: c.upper() for c in news_df.columns}, inplace=True)
        # Remove any duplicate columns created by rename
        news_df = news_df.loc[:, ~news_df.columns.duplicated()]
        # Keep only expected columns for RAW
        expected_cols = ["SOURCE","QUERY","TITLE","DESCRIPTION","CONTENT","URL","AUTHOR","PUBLISHED_AT"]
        for col in expected_cols:
            if col not in news_df.columns:
                news_df[col] = None
        news_df = news_df[expected_cols]
    if news_df.empty:
        print("No news collected.")
        return

    # Load raw
    conn = get_connection()
    ensure_tables(conn)
    # Normalize tz-aware timestamps to UTC-naive
    if "PUBLISHED_AT" in news_df.columns:
        pa = pd.to_datetime(news_df["PUBLISHED_AT"], errors="coerce")
        if getattr(pa.dt, "tz", None) is not None or any(getattr(x, "tzinfo", None) is not None for x in pa.dropna()):
            try:
                pa = pa.dt.tz_convert("UTC").dt.tz_localize(None)
            except Exception:
                try:
                    pa = pa.dt.tz_localize(None)
                except Exception:
                    pass
        news_df["PUBLISHED_AT"] = pa

    write_pandas(conn, news_df, table_name="NEWS_RAW", quote_identifiers=True, auto_create_table=False, use_logical_type=True)

    # Score and load sentiment
    scorer = FinSentiment()
    scored_df = scorer.score_dataframe(news_df, text_cols=["TITLE", "DESCRIPTION", "CONTENT"])
    # Normalize tz in scored as well
    if "PUBLISHED_AT" in scored_df.columns:
        spa = pd.to_datetime(scored_df["PUBLISHED_AT"], errors="coerce")
        if getattr(spa.dt, "tz", None) is not None or any(getattr(x, "tzinfo", None) is not None for x in spa.dropna()):
            try:
                spa = spa.dt.tz_convert("UTC").dt.tz_localize(None)
            except Exception:
                try:
                    spa = spa.dt.tz_localize(None)
                except Exception:
                    pass
        scored_df["PUBLISHED_AT"] = spa

    write_pandas(conn, scored_df, table_name="NEWS_SENTIMENT", quote_identifiers=True, auto_create_table=False, use_logical_type=True)

    print(f"Loaded {len(news_df)} raw and {len(scored_df)} scored rows.")


if __name__ == "__main__":
    main()


