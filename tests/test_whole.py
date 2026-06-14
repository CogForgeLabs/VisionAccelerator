"""Tests for the whole-image (non-box) adapter path — no GPU / no weights."""
import numpy as np

from mosaix import InferenceConfig, PipelineConfig, TileConfig
from mosaix.adapters import available_adapters
from mosaix.adapters.base import ModelAdapter
from mosaix.engine import MosaicEngine
from mosaix.results import FrameResult


def test_registry_has_new_adapters():
    a = set(available_adapters())
    assert {"tagger", "depth", "torchscript", "insightface"} <= a


def test_default_output_kind_is_boxes():
    assert ModelAdapter.output_kind == "boxes"


class _WholeAdapter(ModelAdapter):
    """Fake whole-image adapter: returns one payload dict per input frame."""

    name = "fake-whole"
    output_kind = "whole"

    def predict_batch(self, mosaics):
        out = []
        for i, _ in enumerate(mosaics):
            out.append({"label": (i, f"cls{i}", 0.5),
                        "tags": [("t", 0.9)],
                        "depth_mean": float(i)})
        return out


def test_whole_engine_attaches_payloads():
    tile = TileConfig(grid=1, batch=4)
    cfg = PipelineConfig(tile=tile, inference=InferenceConfig(device="cpu", half=False))
    eng = MosaicEngine(_WholeAdapter(tile, cfg.inference), cfg)
    cells = [np.zeros((tile.cell_height, tile.cell_width, 3), np.uint8) for _ in range(7)]
    frames = list(eng.infer_iter_whole(iter(cells)))
    assert len(frames) == 7
    assert [f.index for f in frames] == list(range(7))
    assert frames[3].label == (3, "cls3", 0.5)
    assert frames[3].tags == [("t", 0.9)]
    assert frames[3].extra == {"depth_mean": 3.0}  # non-label/tags keys -> extra


def test_frameresult_serialises_new_fields():
    fr = FrameResult(index=0, label=(1, "cat", 0.8), tags=[("a", 0.5)],
                     extra={"depth_mean": 2.0})
    d = fr.to_dict()
    assert d["label"] == [1, "cat", 0.8]
    assert d["tags"] == [("a", 0.5)]
    assert d["extra"] == {"depth_mean": 2.0}
