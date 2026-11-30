"""models.py - builds the three models and tunes each one.

Each model is wrapped in a sklearn Pipeline: first fill blanks with the median, then (for
logistic regression only) rescale, then the model. Because the imputer sits INSIDE the
pipeline, when we cross-validate or fit it learns the median from the training rows only.
That is what stops information from the test rows leaking in.
"""

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer                    # fills blanks
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline                       # chains steps together
from sklearn.preprocessing import StandardScaler            # rescales numbers to a similar size


def build_models(seed):
    """Return {name: Pipeline}. class_weight='balanced' makes the rare class count more."""
    return {
        "logistic_regression": Pipeline([
            ("impute", SimpleImputer(strategy="median")),    # blank temperature -> training median
            ("scale", StandardScaler()),                     # linear models need similar-sized inputs
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000,
                                         random_state=seed)),
        ]),
        "random_forest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(class_weight="balanced", n_jobs=-1,
                                             random_state=seed)),
        ]),
        "gradient_boosting": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingClassifier(class_weight="balanced",
                                                     random_state=seed)),
        ]),
    }


def tune_model(name, pipeline, grid, X_train, y_train, config):
    """Try every combination in the grid with cross-validation; return the best fitted pipeline."""
    # The grid keys in config.yaml are plain model settings, so add the "model__" prefix that
    # sklearn needs to reach the model step inside the pipeline.
    param_grid = {f"model__{key}": values for key, values in grid.items()}

    cv = StratifiedKFold(n_splits=config["tuning"]["cv_folds"], shuffle=True,
                         random_state=config["split"]["random_seed"])

    search = GridSearchCV(
        pipeline, param_grid,
        scoring=config["tuning"]["scoring"],                # judge each combination by PR-AUC
        cv=cv,
        n_jobs=config["tuning"]["n_jobs"],
        refit=True,                                         # refit the best one on all training rows
    )
    search.fit(X_train, y_train)

    best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    print(f"[models] {name}: best settings {best} | CV {config['tuning']['scoring']} "
          f"= {search.best_score_:.4f}")
    return search.best_estimator_, best, search.best_score_
