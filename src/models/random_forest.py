"""random_forest.py - model 2: many decision trees voting together.

Handles sharp thresholds such as 90 C and 80 mm/s, so no rescaling is needed.
"""

from sklearn.ensemble import RandomForestClassifier

from .base import BaseModel, make_pipeline


class RandomForestModel(BaseModel):
    """Random forest with median imputing."""

    name = "random_forest"

    def build(self):
        """Return the unfitted pipeline: impute -> random forest.

        class_weight='balanced' makes the rare maintenance class count more.
        """
        classifier = RandomForestClassifier(class_weight="balanced", n_jobs=-1,
                                            random_state=self.seed)
        return make_pipeline(classifier,                    # trees need no scaling
                             impute_strategy=self.impute_strategy)
