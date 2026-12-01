"""main.py - runs the whole pipeline from CSV to saved model.

Usage (from the repo root):   python src/main.py            (or:  bash run.sh)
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

ROOT = Path(__file__).resolve().parent.parent               # repo root, wherever we are run from


def load_config(path):
    """Read config.yaml into a Python dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_experiment(experiment, train_df, test_df, config):
    """Train, tune and evaluate every model for one experiment.

    Returns (results, fitted models, feature columns used, feature importance tables).
    """
    target = config["target"]
    columns = get_feature_columns(config, experiment["include_remaining_life"])
    print(f"\n=== Experiment: {experiment['name']} | {len(columns)} inputs: {columns}")

    X_train, y_train = train_df[columns], train_df[target]  # inputs and answers for training
    X_test, y_test = test_df[columns], test_df[target]      # inputs and answers for testing

    models = build_models(config["split"]["random_seed"])
    results, fitted, importance_tables = [], {}, []
    for name, pipeline in models.items():
        best_model, best_params, cv_score = tune_model(
            name, pipeline, config["models"][name], X_train, y_train, config)
        metrics = evaluate_model(best_model, X_test, y_test)

        # Which inputs does this model rely on most?
        importance = compute_importance(best_model, X_test, y_test,
                                        config["importance"], config["split"]["random_seed"])
        importance.insert(0, "model", name)
        importance.insert(0, "experiment", experiment["name"])
        importance_tables.append(importance)

        results.append({"experiment": experiment["name"], "model": name,
                        "cv_pr_auc": cv_score, "best_params": best_params, **metrics})
        fitted[name] = best_model
    return results, fitted, columns, importance_tables


def main():
    parser = argparse.ArgumentParser(description="EGT309 maintenance prediction pipeline")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"), help="path to config file")
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg = config["data"]
    csv_path = ROOT / data_cfg["csv_path"]                   # all paths are relative to the repo root
    db_path = ROOT / data_cfg["db_path"]

    # 1. CSV -> SQLite -> DataFrame (read back with a SQL query)
    csv_to_sqlite(csv_path, db_path, data_cfg["table_name"])
    df = read_from_sqlite(db_path, data_cfg["table_name"])

    # 2. Feature engineering, then split BEFORE any statistics are learned
    df = add_features(df, config["features"]["temp_threshold"],
                      config["features"]["vibration_threshold"])
    train_df, test_df = split_data(df, config)

    # 3. Run each experiment (sensors-only first, then with remaining life)
    all_results, all_importance, main_saved = [], [], False
    out_dir = ROOT / config["output"]["model_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, experiment in enumerate(config["experiments"]):
        results, fitted, columns, importance = run_experiment(
            experiment, train_df, test_df, config)
        all_results.extend(results)
        all_importance.extend(importance)

        # The first experiment is the main result: save its best model (by PR-AUC on test).
        if i == 0:
            best = max(results, key=lambda r: r["pr_auc"])
            bundle = {"model": fitted[best["model"]],        # the fitted sklearn pipeline
                      "feature_columns": columns,            # the exact inputs it expects, in order
                      "model_name": best["model"],
                      "experiment": experiment["name"]}
            joblib.dump(bundle, out_dir / config["output"]["model_file"])
            print(f"\n[main] saved best model '{best['model']}' ({experiment['name']}) "
                  f"to {out_dir / config['output']['model_file']}")
            main_saved = True

    # 4. Save and print the comparison table
    table = pd.DataFrame(all_results)
    (out_dir / "results.json").write_text(json.dumps(all_results, indent=2, default=str))
    show = ["experiment", "model", "precision", "recall", "f1", "pr_auc", "roc_auc"]
    print("\n=== Test-set results (maintenance class) ===")
    print(table[show].round(3).to_string(index=False))

    # 5. Save feature importance (CSV + charts)
    save_importance(pd.concat(all_importance, ignore_index=True), out_dir)

    assert main_saved, "no model was saved"


if __name__ == "__main__":
    main()