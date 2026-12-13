"""gradient_boosting.py - model 3: trees built one after another, each fixing the last one's errors.

Tree 1 makes predictions and is wrong in places; tree 2 is trained to correct those mistakes;
tree 3 corrects what is still wrong, and so on. The final answer is the sum of all the trees.
"""

from sklearn.ensemble import HistGradientBoostingClassifier

from .base import BaseModel, make_pipeline


class GradientBoostingModel(BaseModel):
    """Histogram gradient boosting with median imputing."""

    name = "gradient_boosting"

    def build(self):
        """Return the unfitted pipeline: impute -> gradient boosting.

        class_weight='balanced' makes the rare maintenance class count more. The settings that
        get tuned (learning_rate, max_iter, max_depth) come from config.yaml via tune().
        """
        classifier = HistGradientBoostingClassifier(class_weight="balanced",
                                                    random_state=self.seed)
        return make_pipeline(classifier,                    # trees need no scaling
                             impute_strategy=self.impute_strategy)
