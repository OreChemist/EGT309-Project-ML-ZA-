"""data_loader.py - gets the data from the CSV into a SQLite database and back out again.

Why SQLite? The project asks for the data to be stored in and read from a database.
Think of it as: the CSV is a loose pile of paper, the database is a filing cabinet
we can ask questions (SQL) to.
"""

import sqlite3                      # Python's built-in SQLite library (nothing to install)
from pathlib import Path            # makes file paths work on both Windows and Linux

import pandas as pd                 # tables of data


def csv_to_sqlite(csv_path, db_path, table_name):
    """Read the CSV and write it into a table inside a SQLite database file."""
    csv_path, db_path = Path(csv_path), Path(db_path)       # turn text paths into Path objects

    if not csv_path.exists():                               # stop early with a clear message
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)                              # read the whole CSV into memory
    db_path.parent.mkdir(parents=True, exist_ok=True)       # make the data/ folder if missing

    with sqlite3.connect(db_path) as conn:                  # open (or create) the database file
        # if_exists="replace" rebuilds the table every run, so re-running never duplicates rows
        df.to_sql(table_name, conn, if_exists="replace", index=False)

    print(f"[data_loader] wrote {len(df):,} rows into table '{table_name}' in {db_path}")
    return len(df)                                          # row count, used by the tests


def read_from_sqlite(db_path, table_name):
    """Read the table back out with a SQL query and return it as a pandas DataFrame."""
    # The table name comes from our own config file, not from a user, so building the query
    # with an f-string is safe here. (SQL cannot take a table name as a ? placeholder.)
    query = f"SELECT * FROM {table_name}"                   # "give me every column of every row"

    with sqlite3.connect(db_path) as conn:                  # open the database
        df = pd.read_sql_query(query, conn)                 # run the query, get a DataFrame

    print(f"[data_loader] read {len(df):,} rows x {df.shape[1]} columns via SQL")
    return df
