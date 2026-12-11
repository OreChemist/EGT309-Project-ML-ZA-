"""voting_ensemble.py - model 4: the combined model.

Soft voting: the three tuned models each predict a probability of "maintenance required", and
the combined model averages them (optionally giving some models more weight). It is built from
the BEST settings already found for logistic regression, random forest and gradient boosting,
so it must be trained AFTER those three (ModelTrainer takes care of the order).

The only thing tuned here is how much weight each member gets (see `voting_ensemble` in config.yaml).
"""

from sklearn.base import clone
from sklearn.ensemble import VotingClassifier
from sklearn.pipeline import Pipeline

from .base import BaseModel


class VotingEnsembleModel(BaseModel):
    """Average of the predicted probabilities of the other models."""

    name = "voting_ensemble"

    def __init__(self, config):
        super().__init__(config)
        self.members = []                                    # [(name, tuned pipeline), ...] set later

    def set_members(self, trained):
        """Receive the tuned models: {name: (fitted pipeline, best settings, CV score)}."""
        self.members = [(name, clone(pipeline)) for name, (pipeline, _, _) in trained.items()]

    def build(self):
        """An unfitted voting model wrapped in a Pipeline so it tunes like every other model."""
        if not self.members:
            raise RuntimeError("VotingEnsembleModel needs set_members() before it can be built.")
        voter = VotingClassifier(estimators=self.members, voting="soft")   # soft = average probabilities
        return Pipeline([("model", voter)])                                # step must be called 'model'
