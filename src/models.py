"""models.py - builds the models (three base models plus a stacking ensemble) and tunes each.

Each model is wrapped in a sklearn Pipeline: first fill blanks with the median, then (for
logistic regression only) rescale, then the model. Because the imputer sits INSIDE the
pipeline, when we cross-validate or fit it learns the median from the training rows only.
That is what stops information from the test rows leaking in.

The stacking ensemble combines the three base models: each one predicts a probability, then
a small logistic regression learns how much to trust each of them.
"""

from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier)
from sklearn.impute import SimpleImputer                    # fills blanks
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline        # chains steps together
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
        "stacking_ensemble": build_stacking(seed),
    }


def build_stacking(seed):
    """Stack the three base models; a logistic regression learns how to weigh their answers."""
    base_models = [
        # Base settings are fixed (taken from the tuned results of the single models),
        # so only the final combiner is tuned. This keeps the search fast.
        ("lr", make_pipeline(StandardScaler(),
                             LogisticRegression(class_weight="balanced", max_iter=1000,
                                                random_state=seed))),
        ("rf", RandomForestClassifier(class_weight="balanced", n_estimators=200, max_depth=10,
                                      min_samples_leaf=20, n_jobs=-1, random_state=seed)),
        ("gb", HistGradientBoostingClassifier(class_weight="balanced", learning_rate=0.05,
                                              max_depth=5, max_iter=200, random_state=seed)),
    ]
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model", StackingClassifier(
            estimators=base_models,
            final_estimator=LogisticRegression(class_weight="balanced", max_iter=1000,
                                               random_state=seed),
            stack_method="predict_proba",   # pass probabilities (not 0/1) to the combiner
            cv=3,                           # base predictions come from held-out folds, no leakage
            n_jobs=1)),
    ])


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