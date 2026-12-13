"""base.py - the shared parts that every model file reuses.

A model file only has to say two things: its name (the key used in config.yaml) and which
classifier it uses. Everything else lives here once, so the model files stay short and cannot
drift apart:
    make_pipeline()   the standard "fill blanks -> (rescale) -> model" recipe
    BaseModel         reading the settings and cross-validated tuning
"""

from abc import ABC, abstractmethod

from sklearn.impute import SimpleImputer                    # fills blank values
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline                       # runs the steps in order
from sklearn.preprocessing import StandardScaler            # rescales numbers to a similar size


def make_pipeline(classifier, scale=False, impute_strategy="median"):
    """Build the standard pipeline used by every model, so this recipe is written only once.

    Takes: an unfitted sklearn classifier; scale=True if the model needs rescaled inputs
    (linear models do; tree models do not); and the imputation strategy ("median", "mean", ...).
    Returns: an UNFITTED Pipeline: imputer -> (optional scaler) -> classifier.
    The classifier step is always named 'model', because tune() reaches its settings through
    the 'model__' prefix. The imputer sits inside the pipeline so its value is learned from
    training rows only (no test-set leakage).
    """
    steps = [("impute", SimpleImputer(strategy=impute_strategy))]   # blank temperature -> filled
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", classifier))
    return Pipeline(steps)


class BaseModel(ABC):
    """Parent class: reads the settings and tunes one model with cross-validated grid search."""

    name = None                         # must match this model's key under `models:` in config.yaml

    def __init__(self, config):
        """Read the tuning settings and THIS model's search grid from the config dictionary."""
        self.seed = config["split"]["random_seed"]      # same seed everywhere = repeatable results
        self.cv_folds = config["tuning"]["cv_folds"]    # cross-validation folds
        self.scoring = config["tuning"]["scoring"]      # metric used to pick the best settings
        self.n_jobs = config["tuning"]["n_jobs"]        # CPU cores to use (-1 = all)
        self.grid = config["models"][self.name]         # {setting: [values]}, this model only

        # How blanks are filled: the config default, unless this model has its own override.
        # .get() keeps older config files working (they fall back to the median).
        imputation = config.get("imputation") or {}
        overrides = imputation.get("per_model") or {}      # an empty YAML block reads as None
        self.impute_strategy = overrides.get(self.name, imputation.get("default", "median"))

    @abstractmethod
    def build(self):
        """Return an UNFITTED sklearn Pipeline whose last step is named 'model'.

        Each model file writes its own version, normally by calling make_pipeline().
        """

    def tune(self, X_train, y_train):
        """Try every setting combination with cross-validation, then refit the best one.

        Takes: the TRAINING inputs and answers only (the test rows are never seen here).
        Returns: (best fitted pipeline, dict of best settings, best cross-validation PR-AUC).
        """
        # The grid keys in config.yaml are plain model settings, so add the "model__" prefix
        # that sklearn needs to reach the model step inside the pipeline.
        param_grid = {f"model__{key}": values for key, values in self.grid.items()}

        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.seed)

        search = GridSearchCV(
            self.build(), param_grid,
            scoring=self.scoring,                           # judge each combination by PR-AUC
            cv=cv,                                          # stratified folds keep class balance
            n_jobs=self.n_jobs,
            refit=True,                                     # refit the best on all training rows
        )
        search.fit(X_train, y_train)                        # only TRAINING rows are used here

        best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        print(f"[ModelTrainer] {self.name}: best settings {best} | "
              f"CV {self.scoring} = {search.best_score_:.4f}")
        return search.best_estimator_, best, search.best_score_
