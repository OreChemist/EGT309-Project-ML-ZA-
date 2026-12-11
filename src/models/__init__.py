"""models package: one file per model, plus the shared base class and the trainer.

main.py keeps using `from models import ModelTrainer`, exactly as before.
"""

from .trainer import ModelTrainer

__all__ = ["ModelTrainer"]
