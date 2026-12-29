"""Loads both models and keeps them apart.

Each model comes with its own predict.py, which does its own preprocessing. This file
never touches features, windows or scalers, so the two pipelines cannot get mixed up.
If one model fails to load, the other still works.
"""
import logging
from dataclasses import dataclass
from importlib import import_module
from types import ModuleType

import pandas as pd

log = logging.getLogger("backend.models")


class ModelUnavailable(Exception):
    """The model could not be loaded."""


@dataclass
class Model:
    title: str
    module_name: str
    module: ModuleType | None = None
    problem: str | None = "Not loaded yet."

    def load(self) -> None:
        """Import the model and make one real prediction, to be sure that it works."""
        try:
            module = import_module(self.module_name)
        except ImportError as error:
            return self._fail(f"A Python package is missing or blocked: {error.name or 'unknown'}.")
        except Exception as error:      # for example, Windows refuses to load a file of the package
            return self._fail(f"One of its Python packages could not start ({type(error).__name__}). It may be blocked by Windows.")
        try:
            module.predict([25.0] * module.min_readings())
        except ImportError as error:    # some packages look for others only when they are used
            self._fail(f"A Python package is missing or blocked: {error.name or 'unknown'}.")
        except FileNotFoundError:
            self._fail("The saved model file is missing. Run its train.py.")
        except Exception as error:      # a damaged file can fail in many ways; the other model must still start
            self._fail(f"The saved model could not be loaded ({type(error).__name__}).")
        else:
            self.module, self.problem = module, None
            log.info("%s is ready", self.title)

    def _fail(self, problem: str) -> None:
        self.module, self.problem = None, problem
        log.exception("%s is unavailable: %s", self.title, problem)

    @property
    def available(self) -> bool:
        return self.module is not None

    def predict(self, temperatures: list[float]) -> tuple[dict, pd.DataFrame]:
        """The latest prediction, and the prediction for every second."""
        if not self.available:
            raise ModelUnavailable(f"{self.title} is unavailable. {self.problem}")
        return self.module.predict(temperatures), self.module.predict_series(temperatures)


MODELS = {
    "xgboost": Model("XGBoost", "xgboost_model.predict"),
    "lstm": Model("LSTM", "lstm_model.predict"),
}


def load_all() -> None:
    for model in MODELS.values():
        model.load()
