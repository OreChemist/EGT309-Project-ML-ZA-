"""logistic_regression.py - model 1: the simple linear baseline.

Easy to explain, and shows what a straight-line rule can achieve. Linear models need inputs of a
similar size, so this pipeline rescales the numbers before fitting.
"""

from sklearn.impute import SimpleImputer                    # fills blanks
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline                       # chains steps together
from sklearn.preprocessing import StandardScaler            # rescales numbers to a similar size

from .base import BaseModel


class LogisticRegressionModel(BaseModel):
    """Logistic regression with median imputing and scaling."""

    name = "logistic_regression"

    def build(self):
        """Return the unfitted pipeline. class_weight='balanced' makes the rare maintenance class count more."""
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),    # blank temperature -> training median
            ("scale", StandardScaler()),                     # linear models need similar-sized inputs
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000,
                                         random_state=self.seed)),
        ])
