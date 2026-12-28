"""Load the exported champion and score loans with it."""

import json
import logging
import pickle
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from training.schema import FEATURES

log = logging.getLogger(__name__)


def library_mismatches(requirements: Path) -> list[str]:
    """Installed libraries whose version differs from the one that saved the model."""
    found = []
    for line in requirements.read_text().split():
        name, _, wanted = line.partition("==")
        try:
            installed = version(name)
        except PackageNotFoundError:
            continue  # mlflow is listed, but the API doesn't need it
        if wanted and installed != wanted:
            found.append(f"{name} is {installed}, the model was saved with {wanted}")
    return found


class Champion:
    """The model folder written by `python -m training.registry export`."""

    def __init__(self, folder: str | Path):
        folder = Path(folder)
        self.card = json.loads((folder / "model_card.json").read_text())
        if self.card["features"] != FEATURES:
            raise ValueError(
                f"The model expects {self.card['features']}, but the contract has {FEATURES}"
            )
        for problem in library_mismatches(folder / "model" / "requirements.txt"):
            log.warning("Library mismatch: %s", problem)
        # Unpickling runs code, so this folder must only ever come from our registry.
        with open(folder / "model" / "model.pkl", "rb") as f:
            self.pipeline = pickle.load(f)
        # Requests already run in parallel threads. A model that also starts one
        # thread per core for each request would make them compete.
        final = self.pipeline[-1]
        if "n_jobs" in final.get_params():
            final.set_params(n_jobs=1)

    @property
    def version(self) -> str:
        return self.card["version"]

    @property
    def threshold(self) -> float:
        return self.card["threshold"]

    def score(self, loans: list[dict]) -> list[float]:
        """Default probability for each loan."""
        frame = pd.DataFrame(loans, columns=FEATURES)
        return [float(p) for p in self.pipeline.predict_proba(frame)[:, 1]]

    def decide(self, probability: float) -> str:
        return "decline" if probability >= self.threshold else "approve"
