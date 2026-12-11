"""trainer.py - station 4: runs every model file in turn.

Each model is wrapped in a sklearn Pipeline: first fill blanks with the median, then (for
logistic regression only) rescale, then the model. Because the imputer sits INSIDE the pipeline,
cross-validation and fitting learn the median from the training rows only. That is what stops
information from the test rows leaking in.

To add another single model: create a new file like random_forest.py, add its class to
MODEL_CLASSES below, and add a grid for it under `models:` in config.yaml.
"""

from .gradient_boosting import GradientBoostingModel
from .logistic_regression import LogisticRegressionModel
from .random_forest import RandomForestModel
from .voting_ensemble import VotingEnsembleModel

# The order here is the order the models are trained and reported.
MODEL_CLASSES = [LogisticRegressionModel, RandomForestModel, GradientBoostingModel]
# The combined model is trained last, because it is built from the three tuned models above.
ENSEMBLE_CLASS = VotingEnsembleModel


class ModelTrainer:
    """Builds the candidate models and tunes each one with cross-validated grid search."""

    def __init__(self, config):
        """Create one object per model, each reading its own search grid from the config."""
        self.models = [model_class(config) for model_class in MODEL_CLASSES]
        self.ensemble = ENSEMBLE_CLASS(config)               # the combined model (trained last)

    def build_models(self):
        """Return {name: unfitted Pipeline} for the three single models (the ensemble is built later)."""
        built = {model.name: model.build() for model in self.models}
        return built                                        # the ensemble is built later in train_all()

    def train_all(self, X_train, y_train):
        """Tune the three single models, then build and tune the combined model from them.

        Takes: the TRAINING inputs and answers only.
        Returns: {name: (fitted pipeline, best settings, CV PR-AUC)} with 4 entries, in this order:
        logistic_regression, random_forest, gradient_boosting, voting_ensemble.
        """
        trained = {model.name: model.tune(X_train, y_train) for model in self.models}

        # Combine the three tuned models into one voting model and tune its weights
        self.ensemble.set_members(trained)
        trained[self.ensemble.name] = self.ensemble.tune(X_train, y_train)
        return trained
