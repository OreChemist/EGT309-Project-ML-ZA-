"""logistic_regression.py - model 1: the simple linear baseline.

Easy to explain, and shows what a straight-line rule can achieve. Linear models need inputs of a
similar size, so this model asks make_pipeline() to rescale the numbers before fitting.
"""

from sklearn.linear_model import LogisticRegression

from .base import BaseModel, make_pipeline


class LogisticRegressionModel(BaseModel):
    """Logistic regression with median imputing and scaling."""

    name = "logistic_regression"

    def build(self):
        """Return the unfitted pipeline: impute -> scale -> logistic regression.

        class_weight='balanced' makes the rare maintenance class count more.
        """
        classifier = LogisticRegression(class_weight="balanced", max_iter=1000,
                                        random_state=self.seed)
        return make_pipeline(classifier, scale=True,        # linear models need scaled inputs
                             impute_strategy=self.impute_strategy)
