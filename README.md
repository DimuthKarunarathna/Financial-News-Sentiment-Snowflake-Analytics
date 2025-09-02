## Architecture

![Financial Sentiment Pipeline Diagram](./diagram.png)

Financial Sentiment + Snowflake Analytics

Quickstart

1) Create virtual env and install deps

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

2) Export Snowflake credentials

export SNOWFLAKE_ACCOUNT=... 
export SNOWFLAKE_USER=...
export SNOWFLAKE_PASSWORD=...
export SNOWFLAKE_WAREHOUSE=...
export SNOWFLAKE_DATABASE=...
export SNOWFLAKE_SCHEMA=...
export SNOWFLAKE_ROLE=...

3) Load stock prices CSV

python src/load_snowflake.py --file data/prices.csv --table stock_prices --infer-datetime

4) Create core tables and views in Snowflake (optional, pipeline creates news tables automatically)

snowsql -a $SNOWFLAKE_ACCOUNT -u $SNOWFLAKE_USER -r $SNOWFLAKE_ROLE -w $SNOWFLAKE_WAREHOUSE -d $SNOWFLAKE_DATABASE -s $SNOWFLAKE_SCHEMA -q "!source sql/ddl.sql; !source sql/views.sql;"

5) Run the ETL to collect and score news

export NEWSAPI_KEY=YOUR_KEY
python src/pipeline.py --tickers AAPL,MSFT --days 3

Tables:
- STOCK_PRICES: your price history
- NEWS_RAW: raw news
- NEWS_SENTIMENT: sentiment-scored news

Views:
- V_SENTIMENT_BY_DAY: daily averages by symbol
- V_PRICE_WITH_SENTIMENT: joined with prices, includes intraday return

Next steps (coming):
- News collectors (NewsAPI, Yahoo Finance)
- Sentiment (FinBERT + VADER)
- ETL pipeline to Snowflake
- Snowflake SQL views to join with prices
- Tableau/Power BI dashboard template

