"""main.py - the manager: runs every station of the pipeline in order, from CSV to saved model.

Walkthrough of one run (the order of MaintenancePipeline.run):
    1. DataLoader.load              CSV -> SQLite -> DataFrame
    2. Preprocessor.add_features    add the 4 engineered columns
    3. Preprocessor.split           80% train / 20% test
    4. for each experiment (sensors_only, then with_remaining_life):
         ModelTrainer.train_all     tune the 3 models + the voting ensemble (training rows only)
         Evaluator.evaluate         score each model on the test rows
         FeatureImportance.compute  permutation importance for each model
    5. save the best model of the first experiment, results.json and the importance files

Usage (from the repo root):   python src/main.py            (or:  bash run.sh)
Options:                      python src/main.py --config path/to/other_config.yaml
"""

import argparse                     # reads command-line options
import json                         # saves the results as a readable file
from pathlib import Path

import joblib                       # saves / loads trained models
import pandas as pd
import yaml                         # reads config.yaml

from data_loader import DataLoader
from evaluate import Evaluator
from feature_importance import FeatureImportance
from models import ModelTrainer
from preprocessing import Preprocessor

ROOT = Path(__file__).resolve().parent.parent               # repo root, wherever we are run from


class MaintenancePipeline:
    """Runs ingest -> clean/engineer -> split -> train/tune -> evaluate -> save."""

    def __init__(self, config_path):
        """Load the config and create one helper object per station."""
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)                 # settings as a Python dictionary
        cfg = self.config

        self.loader = DataLoader(ROOT / cfg["data"]["csv_path"],         # station 1: ingest
                                 ROOT / cfg["data"]["db_path"],
                                 cfg["data"]["table_name"])
        self.preprocessor = Preprocessor(cfg)                            # stations 2-3: clean + features + split
        self.trainer = ModelTrainer(cfg)                                 # station 4: train + tune
        self.evaluator = Evaluator(cfg["evaluation"]["threshold"])       # station 5: evaluate
        self.importance = FeatureImportance(cfg["importance"], cfg["split"]["random_seed"])

        self.target = cfg["target"]                                      # the answer column
        self.out_dir = ROOT / cfg["output"]["model_dir"]                 # where results are saved
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def run_experiment(self, experiment, train_df, test_df):
        """Train, tune, evaluate and explain every model for one experiment.

        Takes: the experiment dict from config.yaml, plus the train and test DataFrames.
        Returns: (results, fitted, columns, importance_tables)
          results            list of 4 dicts: model name, CV score, best settings and test metrics
          fitted             {model name: fitted pipeline}
          columns            the input columns used in this experiment
          importance_tables  list of 4 permutation-importance DataFrames
        """
        columns = self.preprocessor.get_feature_columns(experiment["include_remaining_life"])
        print(f"\n=== Experiment: {experiment['name']} | {len(columns)} inputs: {columns}")

        X_train, y_train = train_df[columns], train_df[self.target]      # inputs and answers for training
        X_test, y_test = test_df[columns], test_df[self.target]          # inputs and answers for testing

        trained = self.trainer.train_all(X_train, y_train)               # tune every model on TRAIN rows only
        results, fitted, importance_tables = [], {}, []
        for name, (model, best_params, cv_score) in trained.items():
            metrics = self.evaluator.evaluate(model, X_test, y_test)     # score on the unseen test rows

            # Which inputs does this model rely on most?
            table = self.importance.compute(model, X_test, y_test)
            table.insert(0, "model", name)
            table.insert(0, "experiment", experiment["name"])
            importance_tables.append(table)

            results.append({"experiment": experiment["name"], "model": name,
                            "cv_pr_auc": cv_score, "best_params": best_params, **metrics})
            fitted[name] = model
        return results, fitted, columns, importance_tables

    def save_best_model(self, experiment, results, fitted, columns):
        """Save the best model of an experiment together with the inputs it expects.

        Takes: the experiment, its results list, the fitted models and the input columns.
        Writes: saved_model/best_model.joblib (a dict holding the pipeline, input columns, model
        name and experiment). Returns: nothing. The winner has the highest CV PR-AUC, not test score.
        """
        # Pick the winner by its cross-validation score on the TRAINING data, not by the test
        # score, so the test set stays untouched until the final report.
        metric = self.config["selection_metric"]
        best = max(results, key=lambda r: r[metric])
        bundle = {"model": fitted[best["model"]],            # the fitted sklearn pipeline
                  "feature_columns": columns,                # the exact inputs it expects, in order
                  "model_name": best["model"],
                  "experiment": experiment["name"]}
        path = self.out_dir / self.config["output"]["model_file"]
        joblib.dump(bundle, path)
        print(f"\n[Pipeline] saved best model '{best['model']}' ({experiment['name']}, "
              f"chosen by {metric}) to {path}")

    def run(self):
        """Run the whole pipeline from CSV to saved outputs.

        Writes into saved_model/: best_model.joblib, results.json (8 rows = 2 experiments x 4 models),
        feature_importance.csv and one importance chart per experiment. Returns: nothing.
        """
        # 1. Ingest: CSV -> SQLite -> DataFrame (fetched with a SQL query)
        df = self.loader.load()

        # 2-3. Clean + engineer features, then split BEFORE any statistic is learned
        df = self.preprocessor.add_features(df)
        train_df, test_df = self.preprocessor.split(df)

        # 4-5. Train, tune and evaluate each experiment (sensors only, then with remaining life)
        all_results, all_importance = [], []
        for i, experiment in enumerate(self.config["experiments"]):
            results, fitted, columns, importance = self.run_experiment(experiment, train_df, test_df)
            all_results.extend(results)
            all_importance.extend(importance)
            if i == 0:                                       # the first experiment is the main result
                self.save_best_model(experiment, results, fitted, columns)

        # 6. Save and print the comparison table
        table = pd.DataFrame(all_results)
        (self.out_dir / "results.json").write_text(json.dumps(all_results, indent=2, default=str))
        show = ["experiment", "model", "precision", "recall", "f1", "pr_auc", "roc_auc"]
        print("\n=== Test-set results (maintenance class) ===")
        print(table[show].round(3).to_string(index=False))

        # 7. Save feature importance (CSV + charts)
        self.importance.save(pd.concat(all_importance, ignore_index=True), self.out_dir)


def main():
    """Read the command line (optional --config path) and run the pipeline."""
    parser = argparse.ArgumentParser(description="EGT309 maintenance prediction pipeline")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"), help="path to config file")
    args = parser.parse_args()
    MaintenancePipeline(args.config).run()


if __name__ == "__main__":
    main()