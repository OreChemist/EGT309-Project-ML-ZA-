"""base.py - the shared parts that every model file reuses.

A model file only has to say two things: its name (the key used in config.yaml) and how to build
its sklearn Pipeline. Everything else (reading settings, cross-validated tuning) lives here once,
so the three model files stay short and cannot drift apart.
"""

from abc import ABC, abstractmethod

from sklearn.model_selection import GridSearchCV, StratifiedKFold


class BaseModel(ABC):
    """Parent class: reads the settings and tunes one model with cross-validated grid search."""

    name = None                                             # must match the key under `models:` in config.yaml

    def __init__(self, config):
        """Read the tuning settings and THIS model's search grid from the config dictionary."""
        self.seed = config["split"]["random_seed"]          # same seed everywhere = repeatable results
        self.cv_folds = config["tuning"]["cv_folds"]        # cross-validation folds
        self.scoring = config["tuning"]["scoring"]          # metric used to pick the best settings
        self.n_jobs = config["tuning"]["n_jobs"]            # CPU cores to use (-1 = all)
        self.grid = config["models"][self.name]             # {setting: [values to try]} for this model only

    @abstractmethod
    def build(self):
        """Return an UNFITTED sklearn Pipeline whose last step is named 'model'.

        Each model file writes its own version (imputer, optional scaler, then the classifier).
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
            cv=cv,                                          # stratified folds keep the class balance
            n_jobs=self.n_jobs,
            refit=True,                                     # refit the best one on all training rows
        )
        search.fit(X_train, y_train)                        # only TRAINING rows are used here

        best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        print(f"[ModelTrainer] {self.name}: best settings {best} | CV {self.scoring} "
              f"= {search.best_score_:.4f}")
        return search.best_estimator_, best, search.best_score_
