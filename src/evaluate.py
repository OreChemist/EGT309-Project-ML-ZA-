"""evaluate.py - scores a trained model on the test rows it has never seen.

Accuracy is misleading here (always saying "no maintenance" scores 80.3%), so we report
precision, recall, F1 and PR-AUC for the maintenance class, as decided in the EDA.

A missed failure costs more than a false alarm, so we also pick a custom cut-off
(threshold) that favours recall. It is chosen on TRAINING data only, never the test rows.
"""

import numpy as np
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def evaluate_model(model, X_test, y_test, threshold=0.5):
    """Return a dict of metrics for one model on the test set, using the given cut-off."""
    probability = model.predict_proba(X_test)[:, 1]         # model's chance that maintenance is needed
    prediction = (probability >= threshold).astype(int)     # turn the chance into a yes/no

    tn, fp, fn, tp = confusion_matrix(y_test, prediction).ravel()   # the four outcome counts

    return {
        "precision": precision_score(y_test, prediction, zero_division=0),  # of predicted yes, how many right
        "recall": recall_score(y_test, prediction),                          # of real yes, how many caught
        "f1": f1_score(y_test, prediction),                                  # balance of the two
        "pr_auc": average_precision_score(y_test, probability),              # quality across all cut-offs
        "roc_auc": roc_auc_score(y_test, probability),                       # ranking quality
        "true_pos": int(tp), "false_pos": int(fp),                           # counts for the report
        "false_neg": int(fn), "true_neg": int(tn),
    }


def find_threshold(model, X_train, y_train, config):
    """Pick the cut-off that maximises F-beta, using cross-validated predictions on TRAIN rows.

    Beta above 1 makes recall count more than precision. Predictions come from rows each
    copy of the model did not train on, so the choice is not flattered by overfitting.
    """
    seed = config["split"]["random_seed"]
    cv = StratifiedKFold(n_splits=config["tuning"]["cv_folds"], shuffle=True, random_state=seed)
    probability = cross_val_predict(clone(model), X_train, y_train, cv=cv,
                                    method="predict_proba",
                                    n_jobs=config["tuning"]["n_jobs"])[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_train, probability)
    precision, recall = precision[:-1], recall[:-1]          # line up with the thresholds list

    beta_sq = config["threshold"]["beta"] ** 2
    denominator = beta_sq * precision + recall
    f_beta = np.divide((1 + beta_sq) * precision * recall, denominator,
                       out=np.zeros_like(denominator), where=denominator > 0)
    return float(thresholds[np.argmax(f_beta)])