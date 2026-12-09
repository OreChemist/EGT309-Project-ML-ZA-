"""feature_importance.py - which inputs does each model rely on most?

Permutation importance: shuffle one input column in the test rows and see how much
PR-AUC drops. A big drop means the model leaned on that column. It works on any sklearn
pipeline, so every model (including any added later) is scored the same way.
"""

import matplotlib
matplotlib.use("Agg")                   # no screen inside Docker, so draw straight to a file
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance


def compute_importance(model, X_test, y_test, imp_cfg, seed):
    """Return a table of feature, importance (mean PR-AUC drop) and std for one model."""
    result = permutation_importance(
        model, X_test, y_test,
        scoring=imp_cfg["scoring"],          # same metric the models were tuned on
        n_repeats=imp_cfg["n_repeats"],      # shuffle several times and average
        random_state=seed,
        n_jobs=imp_cfg["n_jobs"],
    )
    table = pd.DataFrame({"feature": X_test.columns,
                          "importance": result.importances_mean,
                          "std": result.importances_std})
    return table.sort_values("importance", ascending=False).reset_index(drop=True)


def plot_importance(table, path):
    """Draw one bar chart per model for a single experiment and save it as a PNG."""
    models = table["model"].unique()
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4), squeeze=False)
    for ax, name in zip(axes[0], models):
        part = table[table["model"] == name].sort_values("importance")
        ax.barh(part["feature"], part["importance"], xerr=part["std"])
        ax.set_title(name)
        ax.set_xlabel("PR-AUC drop when shuffled")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_importance(all_importance, out_dir):
    """Save the CSV plus one chart per experiment, and print the top features."""
    all_importance.to_csv(out_dir / "feature_importance.csv", index=False)
    for experiment, part in all_importance.groupby("experiment"):
        plot_importance(part, out_dir / f"feature_importance_{experiment}.png")
    print("\n=== Top features (permutation importance) ===")
    print(all_importance.groupby(["experiment", "model"]).head(3).round(4).to_string(index=False))


