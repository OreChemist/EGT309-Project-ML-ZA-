"""trainer.py - station 4: runs every model file in turn.

Each model is wrapped in a sklearn Pipeline: first fill blanks with the median, then (for
logistic regression only) rescale, then the model. Because the imputer sits INSIDE the pipeline,
cross-validation and fitting learn the median from the training rows only. That is what stops
information from the test rows leaking in.

To add a fourth model: create a new file like random_forest.py, add its class to MODEL_CLASSES
below, and add a grid for it under `models:` in config.yaml.
"""

from .gradient_boosting import GradientBoostingModel
from .logistic_regression import LogisticRegressionModel
from .random_forest import RandomForestModel

# The order here is the order the models are trained and reported.
MODEL_CLASSES = [LogisticRegressionModel, RandomForestModel, GradientBoostingModel]


class ModelTrainer:
    """Builds the candidate models and tunes each one with cross-validated grid search."""

    def __init__(self, config):
        """Create one object per model, each reading its own search grid from the config."""
        self.models = [model_class(config) for model_class in MODEL_CLASSES]

    def build_models(self):
        """Return {name: Pipeline} for every model."""
        return {model.name: model.build() for model in self.models}

    def train_all(self, X_train, y_train):
        """Tune every model. Returns {name: (fitted pipeline, best settings, CV score)}."""
        return {model.name: model.tune(X_train, y_train) for model in self.models}
