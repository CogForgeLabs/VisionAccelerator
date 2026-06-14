"""Tests for the adapter layer (no GPU / no model weights required)."""
import numpy as np
import pytest

from mosaix import InferenceConfig, TileConfig
from mosaix.adapters import (
    CallableAdapter,
    available_adapters,
    get_adapter,
    register_adapter,
)
from mosaix.adapters.base import ModelAdapter, resolve_device


def _cfgs():
    return TileConfig(grid=9, batch=4), InferenceConfig(device="cpu", half=False)


def test_registry_has_builtins():
    a = available_adapters()
    assert {"callable", "onnx", "ultralytics"} <= set(a)


def test_resolve_device_cpu():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("cuda:1") == "cuda:1"


def test_callable_adapter_passthrough():
    tile, infer = _cfgs()

    def fn(mosaics):
        return [np.array([[1, 2, 3, 4, 0.9, 0]], np.float32) for _ in mosaics]

    ad = CallableAdapter(fn, tile, infer)
    out = ad.predict_batch([np.zeros((10, 10, 3), np.uint8)] * 3)
    assert len(out) == 3
    assert out[0].shape == (1, 6)


def test_callable_adapter_accepts_5col():
    tile, infer = _cfgs()

    def fn(mosaics):
        return [np.array([[1, 2, 3, 4, 0.9]], np.float32) for _ in mosaics]  # no class

    ad = CallableAdapter(fn, tile, infer)
    out = ad.predict_batch([np.zeros((10, 10, 3), np.uint8)])
    assert out[0].shape == (1, 6)
    assert out[0][0, 5] == 0.0  # defaulted class


def test_callable_adapter_empty():
    tile, infer = _cfgs()
    ad = CallableAdapter(lambda m: [np.zeros((0, 6), np.float32) for _ in m], tile, infer)
    out = ad.predict_batch([np.zeros((10, 10, 3), np.uint8)] * 2)
    assert all(o.shape == (0, 6) for o in out)


def test_callable_adapter_rejects_bad_shape():
    tile, infer = _cfgs()
    ad = CallableAdapter(lambda m: [np.zeros((1, 3), np.float32) for _ in m], tile, infer)
    with pytest.raises(ValueError):
        ad.predict_batch([np.zeros((10, 10, 3), np.uint8)])


def test_register_custom_adapter():
    class Dummy(ModelAdapter):
        name = "dummy"

        def predict_batch(self, mosaics):
            return [np.zeros((0, 6), np.float32) for _ in mosaics]

    register_adapter("dummy", Dummy)
    assert get_adapter("dummy") is Dummy
    assert "dummy" in available_adapters()


def test_register_rejects_non_adapter():
    with pytest.raises(TypeError):
        register_adapter("bad", object)


def test_get_unknown_adapter_raises():
    with pytest.raises(KeyError):
        get_adapter("does-not-exist")
