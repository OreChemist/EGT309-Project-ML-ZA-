"""preprocessing.py - prepares the data for the models.

Three jobs:
  1. add_features        : make new columns from temperature and vibration
  2. get_feature_columns : choose which columns the model is allowed to see
  3. split               : keep 80% of rows for training and 20% for testing
"""

from sklearn.model_selection import train_test_split  # tool that splits rows into train and test


class Preprocessor:  # a class groups the data preparation steps together
    """Prepares the data. All settings come from config.yaml."""

    def __init__(self, config):  # runs once when the object is created
        features = config["features"]  # get the features section of config.yaml
        self.temp_threshold = features["temp_threshold"]            # 90
        self.vibration_threshold = features["vibration_threshold"]  # 80
        self.numeric_features = features["numeric_features"]        # the 5 main inputs
        self.leaky_columns = features["leaky_columns"]              # columns that give away the answer
        self.target = config["target"]                              # maintenance_required
        self.test_size = config["split"]["test_size"]               # 0.2
        self.seed = config["split"]["random_seed"]                  # same split every run

    def add_features(self, df):  # df is the table of machine readings
        """Job 1: make new columns."""
        df = df.copy()  # work on a copy so the original is not changed

        # Remove the minus sign: we only care how strong the vibration is
        df["vibration_abs"] = df["vibration"].abs()  # abs() turns -50 into 50

        # In the three flags below, 1 means yes and 0 means no
        df["temp_missing"] = df["temperature"].isna().astype(int)  # isna() finds blanks; astype(int) turns True/False into 1/0
        df["temp_over_90"] = (df["temperature"] > self.temp_threshold).astype(int)  # 1 if hotter than 90 (a blank counts as 0)
        df["vib_abs_over_80"] = (df["vibration_abs"] > self.vibration_threshold).astype(int)  # 1 if vibration strength is above 80

        return df  # send back the table with the new columns

    def get_feature_columns(self, include_remaining_life):  # the input is True or False
        """Job 2: choose the model inputs."""
        columns = list(self.numeric_features)  # copy of the 5 main inputs

        if include_remaining_life:             # second experiment only
            columns.append("predicted_remaining_life")  # add the 6th input

        # Safety check: stop if a column that reveals the answer was added by mistake
        for column in columns:  # check the chosen columns one by one
            if column == self.target or column in self.leaky_columns:  # is it the answer, or a column that reveals it?
                raise ValueError(f"This column must not be an input: {column}")  # stop the program with an error message

        return columns  # send back the list of input names

    def split(self, df):  # takes the table with the new columns
        """Job 3: split into training and test rows."""
        train_df, test_df = train_test_split(  # returns two tables
            df,  # the table to split
            test_size=self.test_size,  # 0.2 means 20% for testing
            random_state=self.seed,  # fixed seed (67), so the split repeats
            stratify=df[self.target],  # same share of maintenance cases in both parts
        )  # end of the split settings
        print(f"[Preprocessor] training rows: {len(train_df):,}, test rows: {len(test_df):,}")  # show how many rows are in each part
        return train_df, test_df  # send back both tables
