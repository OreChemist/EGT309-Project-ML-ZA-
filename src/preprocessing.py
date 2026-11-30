"""preprocessing.py - turns the raw table into model-ready inputs.

Everything here follows the EDA findings. The one rule to remember: anything that LEARNS a
number from the data (like the median used to fill blanks) must learn it from the training
rows only. That is done inside the sklearn Pipeline in models.py, not here.
"""

import numpy as np                                          # numbers and NaN handling
import pandas as pd                                         # tables of data
from sklearn.model_selection import train_test_split        # splits rows into train / test


def add_features(df, temp_threshold, vibration_threshold):
    """Create the engineered columns found useful in the EDA. Returns a new DataFrame."""
    df = df.copy()                                          # never change the caller's table

    # Negative vibration readings are random sign errors, so keep only the size.
    df["vibration_abs"] = df["vibration"].abs()

    # 1 if the temperature reading was blank, else 0 (lets a model know it was filled in).
    df["temp_missing"] = df["temperature"].isna().astype(int)

    # Threshold flags that mirror the hidden anomaly rule. A blank temperature compares as
    # False, so it becomes 0 here (we cannot know it was hot).
    df["temp_over_90"] = (df["temperature"] > temp_threshold).astype(int)
    df["vib_abs_over_80"] = (df["vibration_abs"] > vibration_threshold).astype(int)

    return df


def get_feature_columns(config, include_remaining_life):
    """Return the list of input columns for one experiment, and refuse leaky columns."""
    columns = list(config["features"]["numeric_features"])  # start from the config list

    if include_remaining_life:                              # second experiment adds this column
        columns.append("predicted_remaining_life")

    # Safety net: if anyone adds a leaky column to the config by mistake, stop loudly.
    leaky = set(config["features"]["leaky_columns"]) | {config["target"]}
    bad = leaky.intersection(columns)
    if bad:
        raise ValueError(f"Leaky columns must not be used as inputs: {sorted(bad)}")

    return columns


def split_data(df, config):
    """Split into train and test, keeping the same 19.7% positive share in both (stratify)."""
    target = config["target"]                               # name of the answer column
    train_df, test_df = train_test_split(
        df,
        test_size=config["split"]["test_size"],             # share of rows kept for testing
        random_state=config["split"]["random_seed"],        # fixed seed = same split every run
        stratify=df[target],                                # keep class balance equal in both parts
    )
    print(f"[preprocessing] train={len(train_df):,} rows, test={len(test_df):,} rows | "
          f"positive rate train={train_df[target].mean():.3f}, test={test_df[target].mean():.3f}")
    return train_df, test_df
