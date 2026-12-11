"""feature_importance.py - which inputs does each model rely on most?

Permutation importance: shuffle one input column in the test rows and see how much PR-AUC drops.
A big drop means the model leaned on that column. It works on any sklearn pipeline, so every
model (including any added later) is scored the same way.
"""

import matplotlib
matplotlib.use("Agg")                   # no screen inside Docker, so draw straight to a file
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance


class FeatureImportance:
    """Computes, plots and saves permutation importance for the trained models."""

    def __init__(self, imp_cfg, seed):
        """imp_cfg: the 'importance' block of config.yaml. seed: random seed for the shuffles."""
        self.scoring = imp_cfg["scoring"]           # same metric the models were tuned on
        self.n_repeats = imp_cfg["n_repeats"]       # shuffle several times and average
        self.n_jobs = imp_cfg["n_jobs"]             # CPU cores to use
        self.seed = seed

    def compute(self, model, X_test, y_test):
        """Measure how much each input matters to one model.

        Takes: a fitted pipeline plus the test inputs and answers.
        Returns: a DataFrame with columns feature, importance (mean PR-AUC drop when that input is
        shuffled) and std, sorted from most to least important.
        """
        result = permutation_importance(
            model, X_test, y_test,
            scoring=self.scoring,
            n_repeats=self.n_repeats,
            random_state=self.seed,
            n_jobs=self.n_jobs,
        )
        table = pd.DataFrame({"feature": X_test.columns,
                              "importance": result.importances_mean,
                              "std": result.importances_std})
        return table.sort_values("importance", ascending=False).reset_index(drop=True)

    def plot(self, table, path):
        """Draw one bar chart per model for a single experiment and save it as a PNG.

        Takes: the importance table (with a 'model' column) and the file path. Returns: nothing.
        """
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

    def save(self, all_importance, out_dir):
        """Save the outputs and print a summary.

        Takes: the combined table for all experiments and models, and the output folder.
        Writes: feature_importance.csv plus one PNG per experiment. Returns: nothing.
        """
        all_importance.to_csv(out_dir / "feature_importance.csv", index=False)
        for experiment, part in all_importance.groupby("experiment"):
            self.plot(part, out_dir / f"feature_importance_{experiment}.png")
        print("\n=== Top features (permutation importance) ===")
        print(all_importance.groupby(["experiment", "model"]).head(3).round(4).to_string(index=False))