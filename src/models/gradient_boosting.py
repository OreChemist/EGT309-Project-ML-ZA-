"""gradient_boosting.py - model 3: trees built one after another, each fixing the last one's mistakes."""

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from .base import BaseModel


class GradientBoostingModel(BaseModel):
    """Histogram gradient boosting with median imputing."""

    name = "gradient_boosting"

    def build(self):
        """Return the unfitted pipeline. class_weight='balanced' makes the rare maintenance class count more."""
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingClassifier(class_weight="balanced",
                                                     random_state=self.seed)),
        ])
