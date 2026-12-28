"""The image must install the library versions that saved the exported model."""

import pytest

from training.config import ROOT

CHAMPION = ROOT / "models" / "champion" / "model" / "requirements.txt"


def pins(path) -> dict[str, str]:
    lines = [x for x in path.read_text().splitlines() if x and not x.startswith("#")]
    return dict(x.split("==") for x in lines)


@pytest.mark.skipif(not CHAMPION.exists(), reason="no exported model")
def test_image_libraries_match_the_model():
    model = pins(CHAMPION)
    del model["mlflow"]  # the API loads the model without it
    image = pins(ROOT / "serving" / "requirements.txt")
    assert {k: image.get(k) for k in model} == model
