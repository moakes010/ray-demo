"""The trained model as one file: what demo.py saves and serve.py loads."""
from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import sklearn

from uav_battery import predict
from uav_battery.battery import PackParams


@dataclass(frozen=True)
class EnduranceModel:
    pack: PackParams
    models: dict                    # {"ml": ..., "hybrid": ...}
    feature_low: np.ndarray         # range each input covered in training
    feature_high: np.ndarray
    sklearn_version: str

    @classmethod
    def from_training(cls, pack, models, X):
        return cls(pack, dict(models), X.min(axis=0), X.max(axis=0), sklearn.__version__)

    def save(self, path):
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        """Only load files you made yourself: unpickling can run code."""
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError(f"{path} does not hold an {cls.__name__}")
        if model.sklearn_version != sklearn.__version__:
            raise RuntimeError(f"{path} was saved with scikit-learn {model.sklearn_version}, but "
                               f"{sklearn.__version__} is installed; retrain or match the version")
        return model

    def predict(self, flights):
        """
        Seconds of flight left for a batch of flights, each given as
        {"temp_c", "cycles", "voltage", "current"}: cycles is how many times the battery has
        been charged, and voltage and current have one sample per second up to now.

        The physics forecast steps every flight forward together, so a batch costs little
        more than a single flight.
        """
        X, states = [], []
        for f in flights:
            x, state = predict.flight_features(self.pack, f["voltage"], f["current"], f["temp_c"],
                                               f["cycles"], [len(f["voltage"]) - 1])
            X.append(x)
            states.append(np.concatenate(state))
        X = np.concatenate(X)
        physics = predict.physics_remaining_time(
            self.pack, [f["temp_c"] for f in flights], [f["cycles"] for f in flights], *np.array(states).T)
        seconds = predict.predict_all(self.models, X, physics)
        outside = (X < self.feature_low) | (X > self.feature_high)
        return [{"seconds_left": {name: float(values[k]) for name, values in seconds.items()},
                 "outside_training_range": [n for n, o in zip(predict.FEATURES, outside[k]) if o]}
                for k in range(len(flights))]
