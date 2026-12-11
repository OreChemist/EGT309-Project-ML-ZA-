"""data_loader.py - station 1 of the pipeline: ingest the data.

The project brief says the data "must be fetched/imported using SQLite, or any similar
packages". So the CSV is first imported into a SQLite database, and the pipeline then
fetches it back with a SQL query.
Analogy: the CSV is a loose pile of paper; the database is a filing cabinet we can ask
questions (SQL) to.
"""

import sqlite3                      # Python's built-in SQLite library (nothing to install)
from pathlib import Path            # file paths that work on both Windows and Linux

import pandas as pd                 # tables of data


class DataLoader:
    """Imports the CSV into a SQLite table and fetches it back as a DataFrame."""

    def __init__(self, csv_path, db_path, table_name):
        """Remember where the CSV is, where the database goes and which table to use."""
        self.csv_path = Path(csv_path)          # the original CSV file
        self.db_path = Path(db_path)            # the SQLite database file (created if missing)
        self.table_name = table_name            # table name inside the database

    def csv_to_sqlite(self):
        """Read the CSV and write it into a SQLite table.

        Takes: nothing (uses the paths given to __init__).
        Returns: the number of rows written (100,000).
        Side effect: creates data/machines.db, rebuilt from scratch on every run.
        """
        if not self.csv_path.exists():                      # stop early with a clear message
            raise FileNotFoundError(f"CSV not found: {self.csv_path}")

        df = pd.read_csv(self.csv_path)                     # read the whole CSV into memory
        self.db_path.parent.mkdir(parents=True, exist_ok=True)   # make data/ if it is missing

        with sqlite3.connect(self.db_path) as conn:         # open (or create) the database file
            # if_exists="replace" rebuilds the table every run, so re-running never duplicates rows
            df.to_sql(self.table_name, conn, if_exists="replace", index=False)

        print(f"[DataLoader] imported {len(df):,} rows into table '{self.table_name}' "
              f"in {self.db_path}")
        return len(df)                                      # row count (handy for tests)

    def read_from_sqlite(self):
        """Fetch the whole table back with a SQL query.

        Takes: nothing. Returns: a DataFrame with 100,000 rows x 13 columns (same as the CSV).
        """
        # The table name comes from our own config file, not from a user, so building the query
        # with an f-string is safe here. (SQL cannot take a table name as a ? placeholder.)
        query = f"SELECT * FROM {self.table_name}"          # "give me every column of every row"

        with sqlite3.connect(self.db_path) as conn:         # open the database
            df = pd.read_sql_query(query, conn)             # run the query, get a DataFrame

        print(f"[DataLoader] fetched {len(df):,} rows x {df.shape[1]} columns with SQL")
        return df

    def load(self):
        """Full ingestion step: CSV -> SQLite -> DataFrame. This is the method main.py calls.

        Returns: the raw DataFrame (nothing cleaned yet).
        """
        self.csv_to_sqlite()                                # import the CSV into the database
        return self.read_from_sqlite()                      # fetch it back with SQL