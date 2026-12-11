"""random_forest.py - model 2: many decision trees voting together.

Handles sharp thresholds such as 90 C and 80 mm/s, so no rescaling is needed.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from .base import BaseModel


class RandomForestModel(BaseModel):
    """Random forest with median imputing."""

    name = "random_forest"

    def build(self):
        """Return the unfitted pipeline. class_weight='balanced' makes the rare maintenance class count more."""
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(class_weight="balanced", n_jobs=-1,
                                             random_state=self.seed)),
        ])
