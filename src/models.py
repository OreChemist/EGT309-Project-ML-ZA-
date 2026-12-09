"""models.py - station 4: build the three models and tune each one.

Each model is wrapped in a sklearn Pipeline: first fill blanks with the median, then (for
logistic regression only) rescale, then the model. Because the imputer sits INSIDE the pipeline,
cross-validation and fitting learn the median from the training rows only. That is what stops
information from the test rows leaking in.
"""

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer                    # fills blanks
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline                       # chains steps together
from sklearn.preprocessing import StandardScaler            # rescales numbers to a similar size


class ModelTrainer:
    """Builds the candidate models and tunes each one with cross-validated grid search."""

    def __init__(self, config):
        """Read the tuning settings and the search grids from the config dictionary."""
        self.seed = config["split"]["random_seed"]          # same seed everywhere = repeatable results
        self.cv_folds = config["tuning"]["cv_folds"]        # cross-validation folds
        self.scoring = config["tuning"]["scoring"]          # metric used to pick the best settings
        self.n_jobs = config["tuning"]["n_jobs"]            # CPU cores to use (-1 = all)
        self.grids = config["models"]                       # {model name: {setting: [values to try]}}

    def build_models(self):
        """Return {name: Pipeline}. class_weight='balanced' makes the rare class count more."""
        return {
            # Simple linear baseline: easy to explain, and shows what a straight-line rule achieves.
            "logistic_regression": Pipeline([
                ("impute", SimpleImputer(strategy="median")),    # blank temperature -> training median
                ("scale", StandardScaler()),                     # linear models need similar-sized inputs
                ("model", LogisticRegression(class_weight="balanced", max_iter=1000,
                                             random_state=self.seed)),
            ]),
            # Many decision trees voting: handles sharp thresholds such as 90 C and 80 mm/s.
            "random_forest": Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("model", RandomForestClassifier(class_weight="balanced", n_jobs=-1,
                                                 random_state=self.seed)),
            ]),
            # Trees built one after another, each fixing the last one's mistakes.
            "gradient_boosting": Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("model", HistGradientBoostingClassifier(class_weight="balanced",
                                                         random_state=self.seed)),
            ]),
        }

    def tune(self, name, pipeline, X_train, y_train):
        """Try every setting combination with cross-validation.

        Returns (best fitted pipeline, best settings, best cross-validation score).
        """
        # The grid keys in config.yaml are plain model settings, so add the "model__" prefix
        # that sklearn needs to reach the model step inside the pipeline.
        param_grid = {f"model__{key}": values for key, values in self.grids[name].items()}

        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.seed)

        search = GridSearchCV(
            pipeline, param_grid,
            scoring=self.scoring,                           # judge each combination by PR-AUC
            cv=cv,                                          # stratified folds keep the class balance
            n_jobs=self.n_jobs,
            refit=True,                                     # refit the best one on all training rows
        )
        search.fit(X_train, y_train)                        # only TRAINING rows are used here

        best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        print(f"[ModelTrainer] {name}: best settings {best} | CV {self.scoring} "
              f"= {search.best_score_:.4f}")
        return search.best_estimator_, best, search.best_score_

    def train_all(self, X_train, y_train):
        """Tune every model. Returns {name: (fitted pipeline, best settings, CV score)}."""
        trained = {}
        for name, pipeline in self.build_models().items():
            trained[name] = self.tune(name, pipeline, X_train, y_train)
        return trained
