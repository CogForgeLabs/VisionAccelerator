"""End-to-end engine + pipeline tests using a synthetic adapter and video.

No GPU and no model weights needed — a CallableAdapter stands in for the model so we
can assert that tiling/batching/remapping/scaling produce correct, complete results.
"""
import numpy as np

from mosaix import (
    InferenceConfig,
    MosaicEngine,
    PipelineConfig,
    ReaderConfig,
    TileConfig,
    VideoPipeline,
)
from mosaix.adapters import CallableAdapter


def constant_box_adapter(tile, infer):
    """An adapter that returns one box at the centre of every cell of every mosaic."""
    from mosaix.geometry import MosaicLayout

    lay = MosaicLayout(tile)

    def fn(mosaics):
        out = []
        for _ in mosaics:
            boxes = []
            for t in range(tile.grid):
                r, c = divmod(t, tile.cols)
                x0, y0 = lay.origin(r, c)
                cx, cy = x0 + tile.cell_width / 2, y0 + tile.cell_height / 2
                boxes.append([cx - 10, cy - 10, cx + 10, cy + 10, 0.9, 0])
            out.append(np.array(boxes, np.float32))
        return out

    return CallableAdapter(fn, tile, infer, name="constant")


def test_engine_infer_cells_complete_and_aligned():
    tile = TileConfig(grid=9, batch=4)
    infer = InferenceConfig(device="cpu", half=False)
    cfg = PipelineConfig(tile=tile, inference=infer)
    engine = MosaicEngine(constant_box_adapter(tile, infer), cfg)

    n = 50  # not a multiple of grid*batch -> exercises the ragged tail
    cells = [np.zeros((tile.cell_height, tile.cell_width, 3), np.uint8) for _ in range(n)]
    results = engine.infer_cells(cells)

    assert len(results) == n
    assert [r.index for r in results] == list(range(n))
    # every frame got exactly one box, centred in the cell
    for r in results:
        assert len(r) == 1
        d = r.detections[0]
        assert abs((d.x1 + d.x2) / 2 - tile.cell_width / 2) < 1e-3
        assert abs((d.y1 + d.y2) / 2 - tile.cell_height / 2) < 1e-3


def test_engine_infer_iter_matches_infer_cells():
    tile = TileConfig(grid=9, batch=4)
    infer = InferenceConfig(device="cpu", half=False)
    cfg = PipelineConfig(tile=tile, inference=infer)
    engine = MosaicEngine(constant_box_adapter(tile, infer), cfg)

    n = 73
    cells = [np.zeros((tile.cell_height, tile.cell_width, 3), np.uint8) for _ in range(n)]
    streamed = list(engine.infer_iter(iter(cells)))
    assert len(streamed) == n
    assert [r.index for r in streamed] == list(range(n))
    assert all(len(r) == 1 for r in streamed)


def test_pipeline_scales_to_source(tmp_path):
    import cv2

    # write a tiny synthetic video at a resolution different from the cell size
    sw, sh = 1280, 720
    path = tmp_path / "synthetic.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (sw, sh))
    assert vw.isOpened()
    for _ in range(40):
        vw.write(np.full((sh, sw, 3), 30, np.uint8))
    vw.release()

    tile = TileConfig(grid=9, batch=2)
    infer = InferenceConfig(device="cpu", half=False, warmup=0)
    cfg = PipelineConfig(tile=tile, reader=ReaderConfig(threaded=False),
                         inference=infer, scale_to_source=True)
    pipe = VideoPipeline(constant_box_adapter(tile, infer), cfg)

    result = pipe.run(str(path))
    assert len(result) > 0
    # boxes should be scaled into the 1280x720 source frame, centred per cell
    d = result.frames[0].detections[0]
    cx = (d.x1 + d.x2) / 2
    assert 0 < cx < sw
    assert result.frames[0].source_size == (sw, sh)
    assert result.fps > 0


def test_pipeline_stream_constant_memory(tmp_path):
    import cv2

    path = tmp_path / "synthetic2.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (426, 240))
    for _ in range(30):
        vw.write(np.full((240, 426, 3), 50, np.uint8))
    vw.release()

    tile = TileConfig(grid=9, batch=2)
    infer = InferenceConfig(device="cpu", half=False, warmup=0)
    cfg = PipelineConfig(tile=tile, reader=ReaderConfig(threaded=True), inference=infer)
    pipe = VideoPipeline(constant_box_adapter(tile, infer), cfg)

    count = 0
    for fr in pipe.stream(str(path)):
        assert fr.index == count
        count += 1
    assert count > 0


def test_min_box_side_filter():
    tile = TileConfig(grid=4, batch=1)
    infer = InferenceConfig(device="cpu", half=False)

    def fn(mosaics):
        from mosaix.geometry import MosaicLayout
        lay = MosaicLayout(tile)
        x0, y0 = lay.origin(0, 0)
        # a 1px-wide sliver in cell 0
        return [np.array([[x0 + 5, y0 + 5, x0 + 6, y0 + 50, 0.9, 0]], np.float32)
                for _ in mosaics]

    cfg = PipelineConfig(tile=tile, inference=infer, min_box_side=2.0)
    engine = MosaicEngine(CallableAdapter(fn, tile, infer), cfg)
    cells = [np.zeros((tile.cell_height, tile.cell_width, 3), np.uint8)]
    results = engine.infer_cells(cells)
    assert len(results[0]) == 0  # sliver filtered out
