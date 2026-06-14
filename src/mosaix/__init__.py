"""mosaix — maximum-throughput video inference for YOLO and any vision model.

The trick: downscale each frame to a small cell, pack ``grid`` cells into one
gutter-padded **mosaic**, and run ``batch`` mosaics through the model in a single
forward pass. One pass then covers ``grid * batch`` frames (e.g. 9 * 32 = 288),
turning a ~150 FPS detector into a 1000+ FPS one — while the gutter + centroid-clip
remapping keeps every frame's detections clean and seam-artifact-free.

Typical use
-----------
>>> import mosaix
>>> pipe = mosaix.VideoPipeline.from_model("yolo11n.pt")
>>> result = pipe.run("video.mp4")
>>> print(result.fps, "FPS")

Tuning
------
>>> from mosaix import VideoPipeline, TileConfig, InferenceConfig
>>> pipe = VideoPipeline.from_model(
...     "yolo11n.pt",
...     tile=TileConfig(grid=9, batch=32, cell_width=426, cell_height=240),
...     inference=InferenceConfig(half=True, conf=0.25, classes=[0]),
... )
"""
from __future__ import annotations

from .adapters import (
    CallableAdapter,
    DepthAdapter,
    FaceAdapter,
    ModelAdapter,
    OnnxAdapter,
    TaggerAdapter,
    TorchScriptAdapter,
    UltralyticsAdapter,
    auto_adapter,
    available_adapters,
    register_adapter,
)
from .config import (
    InferenceConfig,
    PipelineConfig,
    ReaderConfig,
    TileConfig,
)
from .engine import MosaicEngine
from .geometry import MosaicLayout, resize_cell
from .io import AnnotatedVideoWriter, JsonlWriter, VideoReader, probe
from .metrics import Meter
from .pipeline import VideoPipeline
from .results import Detection, FrameResult, RunResult

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # high-level
    "VideoPipeline",
    "MosaicEngine",
    # configs
    "PipelineConfig",
    "TileConfig",
    "ReaderConfig",
    "InferenceConfig",
    # adapters
    "ModelAdapter",
    "UltralyticsAdapter",
    "OnnxAdapter",
    "CallableAdapter",
    "TaggerAdapter",
    "DepthAdapter",
    "TorchScriptAdapter",
    "FaceAdapter",
    "auto_adapter",
    "register_adapter",
    "available_adapters",
    # geometry / io / results / metrics
    "MosaicLayout",
    "resize_cell",
    "VideoReader",
    "probe",
    "AnnotatedVideoWriter",
    "JsonlWriter",
    "Detection",
    "FrameResult",
    "RunResult",
    "Meter",
]
