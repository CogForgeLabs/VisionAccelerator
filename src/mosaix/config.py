"""Configuration objects for the mosaix throughput pipeline.

Everything is a plain :class:`dataclass` so configs are introspectable, picklable,
serialisable to JSON, and trivially overridable from a CLI or YAML file. Each field
carries a comment explaining what it does and how it trades off speed vs. quality.

The three knobs that matter most for throughput are :attr:`TileConfig.grid`,
:attr:`TileConfig.batch`, and :attr:`TileConfig.cell_width` / ``cell_height``. See
``docs/performance.md`` for a tuning guide.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field


@dataclass
class TileConfig:
    """How frames are packed into mosaics and batched onto the GPU.

    The pipeline downscales each video frame to a ``cell_width x cell_height`` cell,
    packs ``grid`` cells into one gutter-padded mosaic image, and runs ``batch``
    mosaics through a single model forward pass. So one forward pass covers
    ``grid * batch`` frames. This amortisation is what turns a ~150 FPS detector into
    a 1000+ FPS one.
    """

    #: Number of frames packed into one mosaic (a.k.a. ``g``). 9 -> a 3x3 grid.
    #: Higher = more amortisation but smaller per-frame resolution inside a fixed
    #: ``imgsz``, which can hurt recall on small objects. 4 (2x2) and 9 (3x3) are
    #: the sweet spots. Must allow a near-square grid for best packing.
    grid: int = 9

    #: Mosaics per model forward pass. Larger batches feed the GPU better, up to the
    #: point where VRAM or kernel occupancy saturates. 32 is a strong default on
    #: 8 GB cards at 240p cells; drop to 8-16 if you OOM, raise to 64 on big GPUs.
    batch: int = 32

    #: Width of one downscaled frame cell, in pixels. 426x240 keeps 16:9 at "240p".
    cell_width: int = 426

    #: Height of one downscaled frame cell, in pixels.
    cell_height: int = 240

    #: Blank pixels inserted between cells (and around the border). The gutter stops
    #: the detector from bleeding an object out of one frame's cell into a neighbour's
    #: cell, which would otherwise create phantom duplicate detections at seams.
    gutter: int = 12

    #: Reference inference size *per cell*. The actual model ``imgsz`` is derived from
    #: this so each cell receives roughly ``imgsz_per_cell`` pixels on its long side
    #: regardless of grid. 256 matches a 426px cell rounded to a multiple of 32.
    imgsz_per_cell: int = 256

    #: Force the derived mosaic ``imgsz`` to this value instead of computing it.
    #: Leave ``None`` to auto-derive (recommended). Set it only to pin a specific
    #: size for a TensorRT engine that was exported at a fixed resolution.
    imgsz_override: int | None = None

    def __post_init__(self) -> None:
        if self.grid < 1:
            raise ValueError("grid must be >= 1")
        if self.batch < 1:
            raise ValueError("batch must be >= 1")
        if self.cell_width < 1 or self.cell_height < 1:
            raise ValueError("cell dimensions must be positive")
        if self.gutter < 0:
            raise ValueError("gutter must be >= 0")

    # ---- derived grid geometry -----------------------------------------
    @property
    def cols(self) -> int:
        """Columns in the mosaic grid (near-square packing)."""
        return int(round(math.sqrt(self.grid)))

    @property
    def rows(self) -> int:
        """Rows in the mosaic grid (enough to hold ``grid`` cells)."""
        return (self.grid + self.cols - 1) // self.cols

    @property
    def mosaic_width(self) -> int:
        return self.gutter + self.cols * (self.cell_width + self.gutter)

    @property
    def mosaic_height(self) -> int:
        return self.gutter + self.rows * (self.cell_height + self.gutter)

    @property
    def imgsz(self) -> int:
        """Square inference size for the whole mosaic, a multiple of 32.

        Scales ``imgsz_per_cell`` up by the grid so each cell keeps roughly the same
        effective resolution. Rounded up to the nearest 32 (a YOLO/stride requirement).
        """
        if self.imgsz_override is not None:
            return int(self.imgsz_override)
        scale = self.imgsz_per_cell / self.cell_width
        longest = max(self.mosaic_width, self.mosaic_height)
        return int(math.ceil(longest * scale / 32) * 32)

    @property
    def frames_per_pass(self) -> int:
        """Frames covered by a single GPU forward pass = grid * batch."""
        return self.grid * self.batch

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(
            cols=self.cols, rows=self.rows, mosaic_width=self.mosaic_width,
            mosaic_height=self.mosaic_height, imgsz=self.imgsz,
            frames_per_pass=self.frames_per_pass,
        )
        return d


@dataclass
class ReaderConfig:
    """Video decoding / frame-sourcing options."""

    #: Process every Nth frame. ``1`` = every frame; ``5`` = 1-in-5 (6x faster, coarser).
    stride: int = 1

    #: Stop after this many *output* frames (after stride). ``None`` = whole video.
    max_frames: int | None = None

    #: Decode backend. ``"opencv"`` is always available. ``"decord"`` is faster if the
    #: ``decord`` package is installed; ``"auto"`` prefers decord then falls back.
    backend: str = "auto"

    #: Run decoding+resize on a background thread so it overlaps GPU inference.
    #: This is essential for true end-to-end throughput on long videos.
    threaded: bool = True

    #: Max frames buffered between the decode thread and the GPU. Larger = smoother
    #: but more host RAM. ~2 forward passes' worth is plenty.
    queue_size: int = 256

    #: Interpolation used when downscaling to a cell. ``"area"`` is best for shrink.
    interpolation: str = "area"


@dataclass
class InferenceConfig:
    """Model-agnostic inference options passed through to the adapter."""

    #: Compute device. ``"cuda"``, ``"cuda:0"``, ``"cpu"``, or ``"auto"``.
    device: str = "auto"

    #: Use FP16 on CUDA. Roughly doubles throughput on modern GPUs at no accuracy
    #: cost for detection. Ignored on CPU.
    half: bool = True

    #: Confidence threshold. Detections below this are dropped before remapping.
    conf: float = 0.25

    #: IoU threshold for the model's internal NMS (where supported).
    iou: float = 0.45

    #: Restrict to these class ids (e.g. ``[0]`` for COCO 'person'). ``None`` = all.
    classes: list | None = None

    #: Warmup forward passes before timing. The first CUDA call pays one-off graph /
    #: autotune costs; warming up makes the reported FPS reflect steady state.
    warmup: int = 3


@dataclass
class PipelineConfig:
    """Top-level config bundling the three stages plus output behaviour."""

    tile: TileConfig = field(default_factory=TileConfig)
    reader: ReaderConfig = field(default_factory=ReaderConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    #: Rescale detection boxes from cell coords back to the *source* frame resolution.
    #: Turn off if you want results in cell (downscaled) space.
    scale_to_source: bool = True

    #: Minimum box side (pixels, in cell space) to keep. Filters slivers created when
    #: a box is clipped to a cell edge.
    min_box_side: float = 2.0

    def to_dict(self) -> dict:
        return {
            "tile": self.tile.to_dict(),
            "reader": asdict(self.reader),
            "inference": asdict(self.inference),
            "scale_to_source": self.scale_to_source,
            "min_box_side": self.min_box_side,
        }
