"""evaluate.py - scores a trained model on the test rows it has never seen.

Accuracy is misleading here (always saying "no maintenance" scores 80.3%), so we report
precision, recall, F1 and PR-AUC for the maintenance class, as decided in the EDA.
"""

from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def evaluate_model(model, X_test, y_test):
    """Return a dict of metrics for one model on the test set."""
    probability = model.predict_proba(X_test)[:, 1]         # model's chance that maintenance is needed
    prediction = (probability >= 0.5).astype(int)           # turn the chance into a yes/no at 0.5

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
