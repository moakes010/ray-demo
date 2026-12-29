"""
Serve the trained model over HTTP with Ray Serve.

    python -m uav_battery.demo --smoke          # trains and writes model.joblib
    python -m uav_battery.serve --model model.joblib

    curl -X POST localhost:8000/predict -H 'content-type: application/json' \\
         -d '{"temp_c": 20, "cycles": 150, "voltage": [24.9, ...], "current": [31.2, ...]}'

Voltage and current are the flight so far, one sample per second. API docs are at /docs.
"""
import argparse
from typing import Annotated

from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator
from ray import serve

from uav_battery.model import EnduranceModel
from uav_battery.predict import MIN_HISTORY_S

MAX_HISTORY_S = 7200        # two hours; also caps the size of a request
Volts = Annotated[float, Field(gt=0, le=100, allow_inf_nan=False)]
Amps = Annotated[float, Field(ge=-500, le=500, allow_inf_nan=False)]

api = FastAPI(title="UAV battery endurance")


class Flight(BaseModel):
    """One flight so far, sampled once per second."""
    temp_c: float = Field(ge=-40, le=60, allow_inf_nan=False)
    cycles: float = Field(ge=0, le=2000, allow_inf_nan=False,
                          description="How many times this battery has been charged")
    voltage: list[Volts] = Field(min_length=MIN_HISTORY_S + 1, max_length=MAX_HISTORY_S)
    current: list[Amps] = Field(min_length=MIN_HISTORY_S + 1, max_length=MAX_HISTORY_S)

    @model_validator(mode="after")
    def same_length(self):
        if len(self.voltage) != len(self.current):
            raise ValueError("voltage and current must have the same number of samples")
        return self


class SecondsLeft(BaseModel):
    physics: float
    ml: float
    hybrid: float


class Prediction(BaseModel):
    seconds_left: SecondsLeft
    outside_training_range: list[str] = Field(
        description="Inputs beyond what the models were trained on. If any are listed, don't "
                    "rely on the ml and hybrid numbers.")


@serve.deployment(ray_actor_options={"num_cpus": 1}, max_ongoing_requests=128)
@serve.ingress(api)
class EnduranceService:
    def __init__(self, model: EnduranceModel):
        self.model = model
        warm_up = {"temp_c": 20.0, "cycles": 0.0, "voltage": [24.0] * 120, "current": [25.0] * 120}
        self.model.predict([warm_up])       # so the first real request isn't slow

    def reconfigure(self, config: dict):
        self._predict.set_max_batch_size(config["max_batch_size"])
        self._predict.set_batch_wait_timeout_s(config["batch_wait_s"])

    # Requests that arrive together are answered together. The forecast is vectorized across
    # flights, so a batch of 32 costs far less than 32 separate calls.
    @serve.batch(max_batch_size=32, batch_wait_timeout_s=0.005)
    async def _predict(self, flights: list) -> list:
        return self.model.predict(flights)

    @api.post("/predict", response_model=Prediction)
    async def predict(self, flight: Flight):
        return await self._predict(flight.model_dump())


def build(model: EnduranceModel, replicas=2, max_batch_size=32, batch_wait_s=0.005):
    """The model travels with the app, so replicas on other machines don't need the file."""
    return EnduranceService.options(
        num_replicas=replicas,
        user_config={"max_batch_size": max_batch_size, "batch_wait_s": batch_wait_s},
    ).bind(model)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="model.joblib")
    p.add_argument("--replicas", type=int, default=2)
    p.add_argument("--max-batch-size", type=int, default=32)
    p.add_argument("--host", default="127.0.0.1", help="the endpoint has no login; keep it private")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    serve.start(http_options={"host": args.host, "port": args.port})
    serve.run(build(EnduranceModel.load(args.model), args.replicas, args.max_batch_size), blocking=True)


if __name__ == "__main__":
    main()
