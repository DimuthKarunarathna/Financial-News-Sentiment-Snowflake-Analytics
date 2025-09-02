import os
import sys
import argparse
from typing import Optional

import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential

import snowflake.connector


def get_env(name: str, required: bool = True, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(name, default)
    if required and (value is None or value == ""):
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def get_connection():
    return snowflake.connector.connect(
        account=get_env("SNOWFLAKE_ACCOUNT"),
        user=get_env("SNOWFLAKE_USER"),
        password=get_env("SNOWFLAKE_PASSWORD"),
        warehouse=get_env("SNOWFLAKE_WAREHOUSE"),
        database=get_env("SNOWFLAKE_DATABASE"),
        schema=get_env("SNOWFLAKE_SCHEMA"),
        role=get_env("SNOWFLAKE_ROLE", required=False),
    )


def infer_snowflake_type(dtype) -> str:
    if pd.api.types.is_integer_dtype(dtype):
        return "NUMBER"
    if pd.api.types.is_float_dtype(dtype):
        return "FLOAT"
    if pd.api.types.is_bool_dtype(dtype):
        return "BOOLEAN"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "TIMESTAMP_NTZ"
    return "VARCHAR"


def create_table_if_not_exists(cur, table: str, df: pd.DataFrame):
    cols = []
    for col, dtype in df.dtypes.items():
        cols.append(f'{col.upper()} {infer_snowflake_type(dtype)}')
    ddl = f'CREATE TABLE IF NOT EXISTS {table.upper()} ({", ".join(cols)})'
    cur.execute(ddl)


def table_exists(cur, table: str) -> bool:
    cur.execute(f"SHOW TABLES LIKE '{table.upper()}'")
    rows = cur.fetchall()
    return len(rows) > 0


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=8))
def load_dataframe(conn, table: str, df: pd.DataFrame, chunk_size: int = 10000, recreate: bool = False, no_create: bool = False):
    cur = conn.cursor()
    try:
        if recreate and table_exists(cur, table):
            cur.execute(f"DROP TABLE {table.upper()}")
        if not no_create:
            create_table_if_not_exists(cur, table, df)

        # Use write_pandas for efficient loading
        try:
            from snowflake.connector.pandas_tools import write_pandas
        except Exception as exc:
            raise RuntimeError(f"Failed to import write_pandas: {exc}")

        table_upper = table.upper()
        success, nchunks, nrows, _ = write_pandas(
            conn,
            df,
            table_name=table_upper,
            quote_identifiers=False,
            auto_create_table=False,
            chunk_size=chunk_size,
        )
        if not success:
            raise RuntimeError("write_pandas reported failure")
        return nrows
    finally:
        cur.close()


def main():
    parser = argparse.ArgumentParser(description="Load CSV into Snowflake table")
    parser.add_argument("--file", required=True, help="Path to CSV file")
    parser.add_argument("--table", required=True, help="Target Snowflake table name")
    parser.add_argument("--infer-datetime", action="store_true", help="Infer datetime columns")
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate table from CSV schema")
    parser.add_argument("--no-create", action="store_true", help="Do not create table; assume it exists")
    args = parser.parse_args()

    if not os.path.exists(args.file):
        print(f"File not found: {args.file}", file=sys.stderr)
        sys.exit(1)

    # Read CSV
    df = pd.read_csv(args.file)
    if args.infer_datetime:
        for col in df.columns:
            if col.lower() in {"date", "datetime", "timestamp"} or col.lower().endswith("_date"):
                with pd.option_context('mode.chained_assignment', None):
                    try:
                        parsed = pd.to_datetime(df[col])
                        # If this is a trade date, keep as date only to match DATE type in Snowflake
                        if col.upper() == "TRADE_DATE":
                            df[col] = parsed.dt.date.astype(str)
                        else:
                            df[col] = parsed
                    except Exception:
                        pass

    # Normalize column names to upper for Snowflake convention
    df.columns = [c.upper() for c in df.columns]
    # Avoid reserved words (DATE) by renaming
    if "DATE" in df.columns:
        df.rename(columns={"DATE": "TRADE_DATE"}, inplace=True)

    conn = get_connection()
    try:
        inserted = load_dataframe(conn, args.table, df, recreate=args.recreate, no_create=args.no_create)
        print(f"Loaded {inserted} rows into {args.table.upper()}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()


