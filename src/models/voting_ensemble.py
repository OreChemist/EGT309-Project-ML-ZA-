"""voting_ensemble.py - model 4: the combined model.

Soft voting: the three tuned models each predict a probability of "maintenance required", and
the combined model averages them (optionally giving some models more weight). It is built from
the BEST settings already found for logistic regression, random forest and gradient boosting,
so it must be trained AFTER those three (ModelTrainer takes care of the order).

The only thing tuned here is how much weight each member gets
(see `voting_ensemble` in config.yaml).
"""

from sklearn.base import clone
from sklearn.ensemble import VotingClassifier
from sklearn.pipeline import Pipeline

from .base import BaseModel


class VotingEnsembleModel(BaseModel):
    """Average of the predicted probabilities of the other models."""

    name = "voting_ensemble"

    def __init__(self, config):
        """Read the settings like every model, and start with no members.

        The members (the three tuned models) are supplied later by set_members().
        """
        super().__init__(config)
        self.members = []                       # [(name, tuned pipeline), ...] set later

    def set_members(self, trained):
        """Receive the three tuned models, as returned by their tune() calls.

        Takes: {name: (fitted pipeline, best settings, CV score)}. Returns: nothing.
        Each pipeline is cloned (copied unfitted) because VotingClassifier refits its members.
        """
        self.members = [(name, clone(pipeline))
                        for name, (pipeline, _, _) in trained.items()]

    def build(self):
        """Return an unfitted soft-voting model wrapped in a Pipeline.

        Wrapping it in a Pipeline lets it be tuned like every other model.
        Raises: RuntimeError if set_members() was not called first.
        """
        if not self.members:
            raise RuntimeError("VotingEnsembleModel needs set_members() "
                               "before it can be built.")
        voter = VotingClassifier(estimators=self.members,
                                 voting="soft")         # soft = average the probabilities
        return Pipeline([("model", voter)])             # the step must be called 'model'
