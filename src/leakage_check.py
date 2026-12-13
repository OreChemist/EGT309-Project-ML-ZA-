"""leakage_check.py - proves WHY the derived columns are excluded from the model inputs.

The EDA found that maintenance_required is exactly
    machine_status == 2  OR  anomaly_flag == 1  OR  failure_type != "Normal"
    OR  remaining life < 20.
So a model that is handed those columns does not learn anything about the machines; it just
reads the answer. This script trains one quick model on the sensor inputs, then adds each
suspect column and shows how the test scores jump.

Usage (from the repo root):   python src/leakage_check.py
This is a supporting experiment; it is NOT part of the main pipeline run.
"""

from pathlib import Path

import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from data_loader import DataLoader
from models.base import make_pipeline           # the same pipeline recipe the real models use
from preprocessing import Preprocessor

ROOT = Path(__file__).resolve().parent.parent               # repo root


class LeakageCheck:
    """Trains one quick model with and without each suspect column."""

    def __init__(self, config):
        """Prepare the data exactly as the main pipeline does."""
        self.config = config
        self.preprocessor = Preprocessor(config)
        loader = DataLoader(ROOT / config["data"]["csv_path"], ROOT / config["data"]["db_path"],
                            config["data"]["table_name"])
        df = self.preprocessor.add_features(loader.load())
        # failure_type is text, so turn it into numbers (a code per category) for the model
        df["failure_type"] = df["failure_type"].astype("category").cat.codes
        self.target = config["target"]
        self.train_df, self.test_df = self.preprocessor.split(df)
        self.params = config["leakage_check"]["model_params"]   # fixed quick-model settings
        self.seed = config["split"]["random_seed"]

    def score(self, columns):
        """Train a quick model on these input columns and score it on the test rows.

        Takes: a list of column names. Returns: a dict with precision, recall, f1 and accuracy.
        """
        classifier = HistGradientBoostingClassifier(class_weight="balanced",
                                                    random_state=self.seed, **self.params)
        model = make_pipeline(classifier)               # impute -> model, built in one shared place
        model.fit(self.train_df[columns], self.train_df[self.target])
        prediction = model.predict(self.test_df[columns])
        truth = self.test_df[self.target]
        return {"precision": precision_score(truth, prediction, zero_division=0),
                "recall": recall_score(truth, prediction),
                "f1": f1_score(truth, prediction),
                "accuracy": accuracy_score(truth, prediction)}

    def run(self):
        """Score the sensor-only baseline, then add each suspect column, then all of them.

        Returns: a 6-row DataFrame (one row per input set).
        Side effect: saves it to saved_model/leakage_check.csv.
        A big jump in recall or accuracy over the baseline means that column leaks the answer.
        """
        base = self.preprocessor.get_feature_columns(include_remaining_life=False)
        rows = [{"inputs": "sensors only (our main model)", **self.score(base)}]
        for column in self.preprocessor.leaky_columns:           # one derived column at a time
            rows.append({"inputs": f"sensors + {column}", **self.score(base + [column])})
        with_life = self.preprocessor.get_feature_columns(include_remaining_life=True)
        everything = with_life + self.preprocessor.leaky_columns   # column names come from config
        rows.append({"inputs": "sensors + remaining life + all derived columns",
                     **self.score(everything)})

        table = pd.DataFrame(rows)
        out = ROOT / self.config["output"]["model_dir"] / "leakage_check.csv"
        table.to_csv(out, index=False)
        print("\n=== Leakage check (test set) ===")
        print(table.round(3).to_string(index=False))
        print(f"\n[LeakageCheck] saved to {out}")
        return table


if __name__ == "__main__":
    with open(ROOT / "config.yaml", "r", encoding="utf-8") as f:
        LeakageCheck(yaml.safe_load(f)).run()
