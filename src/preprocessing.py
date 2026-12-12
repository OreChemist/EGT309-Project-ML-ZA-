"""preprocessing.py - stations 2 and 3: cleaning, feature engineering and the train/test split.

Everything here follows the EDA findings. One rule to remember: anything that LEARNS a number
from the data (like the median used to fill blank temperatures) must learn it from the
training rows only. That is done inside each model's sklearn Pipeline (src/models/), not here,
so no information from the test rows leaks into training.

Walkthrough order: add_features() -> split() -> get_feature_columns() (called once per experiment).
"""

from sklearn.model_selection import train_test_split        # splits rows into train / test


class Preprocessor:
    """Builds the engineered columns, picks the model inputs and splits the data."""

    def __init__(self, config):
        """Read the settings this class needs from the config dictionary."""
        feat = config["features"]
        self.temp_threshold = feat["temp_threshold"]            # EDA: anomaly above this temp
        self.vibration_threshold = feat["vibration_threshold"]  # EDA: anomaly above this size
        self.numeric_features = list(feat["numeric_features"])  # inputs used in every experiment
        self.remaining_life_column = feat["remaining_life_column"]   # extra 2nd-experiment input
        self.leaky_columns = list(feat["leaky_columns"])        # columns that give the answer away
        self.target = config["target"]                          # the column we predict
        self.test_size = config["split"]["test_size"]           # share of rows kept for testing
        self.seed = config["split"]["random_seed"]              # fixed seed = same split every run

    def add_features(self, df):
        """Create the engineered columns found useful in the EDA.

        Takes: the raw DataFrame (13 columns).
        Returns: a copy with 4 extra columns (17 in total): vibration_abs, temp_missing,
        temp_over_90 and vib_abs_over_80. The original columns are left untouched.
        Note: 90 and 80 appear in the column names for readability; the real cut-offs
        come from config.yaml (temp_threshold, vibration_threshold).
        """
        df = df.copy()                                      # never change the caller's table

        # Negative vibration readings are random sign errors (about 6.7% in every group),
        # so we keep only the size of the reading.
        df["vibration_abs"] = df["vibration"].abs()

        # 1 if the temperature reading was blank (14% are), else 0. Lets a model know that the
        # value was filled in rather than measured.
        df["temp_missing"] = df["temperature"].isna().astype(int)

        # Threshold flags that mirror the hidden anomaly rule found in the EDA. A blank
        # temperature compares as False, so it becomes 0 here (we cannot know it was hot).
        df["temp_over_90"] = (df["temperature"] > self.temp_threshold).astype(int)
        df["vib_abs_over_80"] = (df["vibration_abs"] > self.vibration_threshold).astype(int)

        return df

    def get_feature_columns(self, include_remaining_life):
        """Return the list of input columns for one experiment, and refuse leaky columns.

        Takes: True for the second experiment (adds the remaining-life column), else False.
        Returns: a list of column names (5 sensor inputs, or 6 with remaining life).
        Raises: ValueError if a leaky column or the target was put in the config list.
        """
        columns = list(self.numeric_features)               # start from the config list

        if include_remaining_life:                          # the second experiment adds this column
            columns.append(self.remaining_life_column)      # name comes from config.yaml

        # Safety net: if anyone adds a leaky column to the config by mistake, stop loudly.
        forbidden = set(self.leaky_columns) | {self.target}
        bad = forbidden.intersection(columns)
        if bad:
            raise ValueError(f"Leaky columns must not be used as inputs: {sorted(bad)}")

        return columns

    def split(self, df):
        """Split into train and test, keeping the same ~19.7% positive share in both (stratify).

        Takes: the DataFrame with engineered columns.
        Returns: (train_df, test_df) with 80,000 and 20,000 rows. Same seed = same split.
        """
        train_df, test_df = train_test_split(
            df,
            test_size=self.test_size,                       # share of rows kept for testing
            random_state=self.seed,                         # fixed seed = same split every run
            stratify=df[self.target],                       # keep class balance equal in both parts
        )
        print(f"[Preprocessor] train={len(train_df):,} rows, test={len(test_df):,} rows | "
              f"positive rate train={train_df[self.target].mean():.3f}, "
              f"test={test_df[self.target].mean():.3f}")
        return train_df, test_df
