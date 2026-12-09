"""main.py - runs the whole pipeline from CSV to saved model.

Usage (from the repo root):   python src/main.py            (or:  bash run.sh)

PIPELINE MAP:
  config.yaml -> CSV -> SQLite -> DataFrame -> add features -> split 80/20
  -> [per experiment: pick columns -> tune 3 models -> evaluate on test -> feature importance]
  -> save best model + results.json + feature importance (CSV + charts)
"""

import argparse                     # reads command-line options
import json                         # saves the results as a readable file
from pathlib import Path

import joblib                       # saves / loads trained models
import pandas as pd
import yaml                         # reads config.yaml

from data_loader import csv_to_sqlite, read_from_sqlite
from evaluate import evaluate_model
from feature_importance import compute_importance, save_importance
from models import build_models, tune_model
from preprocessing import add_features, get_feature_columns, split_data

# FEATURE: Location-independent paths - works from any working directory
ROOT = Path(__file__).resolve().parent.parent               # repo root, wherever we are run from


def load_config(path):
    """Read config.yaml into a Python dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        # FEATURE: Config-driven design - all settings live in config.yaml;
        # safe_load avoids running arbitrary code from YAML
        return yaml.safe_load(f)


def run_experiment(experiment, train_df, test_df, config):
    """Train, tune and evaluate every model for one experiment.

    Returns (results, fitted models, feature columns used, feature importance tables).
    """
    target = config["target"]

    # FEATURE: Controlled experiment - the only difference between runs is the input columns
    columns = get_feature_columns(config, experiment["include_remaining_life"])
    print(f"\n=== Experiment: {experiment['name']} | {len(columns)} inputs: {columns}")

    # X = inputs, y = the answer the model must predict
    X_train, y_train = train_df[columns], train_df[target]  # inputs and answers for training
    X_test, y_test = test_df[columns], test_df[target]      # inputs and answers for testing

    models = build_models(config["split"]["random_seed"])
    results, fitted, importance_tables = [], {}, []

    # FEATURE: Fair comparison - every model gets the same data, same split, same tuning method
    for name, pipeline in models.items():
        # Order matters: tune on TRAIN data only, evaluate on TEST data only
        best_model, best_params, cv_score = tune_model(
            name, pipeline, config["models"][name], X_train, y_train, config)
        metrics = evaluate_model(best_model, X_test, y_test)

        # FEATURE: Permutation importance - which inputs does this model rely on most?
        importance = compute_importance(best_model, X_test, y_test,
                                        config["importance"], config["split"]["random_seed"])
        importance.insert(0, "model", name)
        importance.insert(0, "experiment", experiment["name"])
        importance_tables.append(importance)

        # One flat record per model, so results.json becomes a ready-made comparison table
        results.append({"experiment": experiment["name"], "model": name,
                        "cv_pr_auc": cv_score, "best_params": best_params, **metrics})
        fitted[name] = best_model
    return results, fitted, columns, importance_tables


def main():
    # FEATURE: Command-line control - run with --config other.yaml to test
    # alternative settings without editing code
    parser = argparse.ArgumentParser(description="EGT309 maintenance prediction pipeline")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"), help="path to config file")
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg = config["data"]
    csv_path = ROOT / data_cfg["csv_path"]                   # all paths are relative to the repo root
    db_path = ROOT / data_cfg["db_path"]

    # STEP 1 of 5: CSV -> SQLite -> DataFrame (read back with a SQL query)
    csv_to_sqlite(csv_path, db_path, data_cfg["table_name"])
    df = read_from_sqlite(db_path, data_cfg["table_name"])

    # STEP 2 of 5: Feature engineering, then split BEFORE any statistics are learned
    # NOTE: features are built before the split because they are row-by-row calculations
    # that learn nothing from other rows, so there is no leakage
    df = add_features(df, config["features"]["temp_threshold"],
                      config["features"]["vibration_threshold"])

    # FEATURE: Split before learning - nothing is learned from the test rows
    train_df, test_df = split_data(df, config)

    # FEATURE: Export processed data so it can be inspected outside the pipeline
    processed_dir = ROOT / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_dir / "processed_all.csv", index=False)
    train_df.to_csv(processed_dir / "train.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)
    print(f"[main] saved processed data to {processed_dir}")

    # STEP 3 of 5: Run each experiment (sensors-only first, then with remaining life)
    all_results, all_importance, main_saved = [], [], False
    out_dir = ROOT / config["output"]["model_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, experiment in enumerate(config["experiments"]):
        results, fitted, columns, importance = run_experiment(
            experiment, train_df, test_df, config)
        all_results.extend(results)
        all_importance.extend(importance)

        # FEATURE: Main-result rule - only the first experiment (sensors_only) is saved,
        # because the second depends on another system's prediction
        if i == 0:
            # NOTE: this picks by TEST pr_auc. Selecting by cv_pr_auc would keep the
            # test set fully untouched
            best = max(results, key=lambda r: r["pr_auc"])

            # FEATURE: Self-describing model bundle - stores the fitted pipeline plus the
            # exact columns it expects, so it can be reloaded safely
            bundle = {"model": fitted[best["model"]],        # the fitted sklearn pipeline
                      "feature_columns": columns,            # the exact inputs it expects, in order
                      "model_name": best["model"],
                      "experiment": experiment["name"]}

            # FEATURE: Model persistence - the trained model can be reused without retraining
            joblib.dump(bundle, out_dir / config["output"]["model_file"])
            print(f"\n[main] saved best model '{best['model']}' ({experiment['name']}) "
                  f"to {out_dir / config['output']['model_file']}")
            main_saved = True

    # STEP 4 of 5: Save and print the comparison table
    table = pd.DataFrame(all_results)

    # FEATURE: Human-readable results - saved as JSON for the report;
    # default=str handles any non-JSON types
    (out_dir / "results.json").write_text(json.dumps(all_results, indent=2, default=str))
    show = ["experiment", "model", "precision", "recall", "f1", "pr_auc", "roc_auc"]
    print("\n=== Test-set results (maintenance class) ===")
    print(table[show].round(3).to_string(index=False))

    # Sanity check: the run is a failure if no model was saved
    assert main_saved, "no model was saved"

    # STEP 5 of 5: Save feature importance (CSV + charts)
    save_importance(pd.concat(all_importance, ignore_index=True), out_dir)


# Runs only when executed directly, not when imported (e.g. by tests)
if __name__ == "__main__":
    main()