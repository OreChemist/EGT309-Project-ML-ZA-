"""evaluate.py - station 5: score a trained model on the test rows it has never seen.

Accuracy is misleading here (always saying "no maintenance" scores 80.3%), so we report
precision, recall, F1 and PR-AUC for the maintenance class, as decided in the EDA.
"""

from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


class Evaluator:
    """Computes the metrics for one model on the test set."""

    def __init__(self, threshold=0.5):
        """threshold: predicted chance at or above which we call a row 'needs maintenance'."""
        self.threshold = threshold

    def evaluate(self, model, X_test, y_test):
        """Score one fitted model on the test rows.

        Takes: the fitted pipeline, the test inputs and the true test answers.
        Returns: a dict with precision, recall, f1, pr_auc, roc_auc and the four counts
        (true_pos, false_pos, false_neg, true_neg). Precision, recall and F1 use the 0.5 threshold.
        """
        probability = model.predict_proba(X_test)[:, 1]     # model's chance that maintenance is needed
        prediction = (probability >= self.threshold).astype(int)     # turn the chance into yes/no

        tn, fp, fn, tp = confusion_matrix(y_test, prediction).ravel()   # the four outcome counts

        return {
            "precision": precision_score(y_test, prediction, zero_division=0),  # of alerts, how many were real
            "recall": recall_score(y_test, prediction),                          # of real cases, how many caught
            "f1": f1_score(y_test, prediction),                                  # balance of the two
            "pr_auc": average_precision_score(y_test, probability),              # quality across all cut-offs
            "roc_auc": roc_auc_score(y_test, probability),                       # ranking quality
            "true_pos": int(tp), "false_pos": int(fp),                           # counts for the report
            "false_neg": int(fn), "true_neg": int(tn),
        }
