from training.data import prepare
from training.describe import describe
from training.schema import FEATURES


def test_schema_doc_covers_every_feature(cfg):
    prepare(cfg)
    text, stats = describe(cfg)
    assert all(f"`{name}`" in text for name in FEATURES)
    assert set(stats["numeric"]) | set(stats["categorical"]) == set(FEATURES)
