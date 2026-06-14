"""Tests for the mosaic geometry — the throughput-critical, model-free core."""
import numpy as np
import pytest

from mosaix import MosaicLayout, TileConfig


def test_grid_dimensions():
    cfg = TileConfig(grid=9, cell_width=426, cell_height=240, gutter=12)
    assert cfg.cols == 3 and cfg.rows == 3
    assert cfg.mosaic_width == 12 + 3 * (426 + 12)
    assert cfg.mosaic_height == 12 + 3 * (240 + 12)
    assert cfg.imgsz % 32 == 0
    assert cfg.frames_per_pass == 9 * cfg.batch


def test_grid_4_and_16():
    assert TileConfig(grid=4).cols == 2 and TileConfig(grid=4).rows == 2
    assert TileConfig(grid=16).cols == 4 and TileConfig(grid=16).rows == 4


def test_assemble_places_cells():
    cfg = TileConfig(grid=9)
    lay = MosaicLayout(cfg)
    cells = [np.full((cfg.cell_height, cfg.cell_width, 3), i + 1, np.uint8)
             for i in range(9)]
    mosaic = lay.assemble(cells)
    assert mosaic.shape == (cfg.mosaic_height, cfg.mosaic_width, 3)
    # each cell's content lands at its origin
    for t in range(9):
        r, c = divmod(t, cfg.cols)
        x0, y0 = lay.origin(r, c)
        patch = mosaic[y0 + 5, x0 + 5]
        assert (patch == t + 1).all()
    # gutter stays black
    assert (mosaic[0, 0] == 0).all()


def test_assemble_partial_chunk_leaves_blanks():
    cfg = TileConfig(grid=9)
    lay = MosaicLayout(cfg)
    cells = [np.full((cfg.cell_height, cfg.cell_width, 3), 5, np.uint8) for _ in range(4)]
    mosaic = lay.assemble(cells)
    # cell 8 (last) untouched -> black
    r, c = divmod(8, cfg.cols)
    x0, y0 = lay.origin(r, c)
    assert (mosaic[y0 + 5, x0 + 5] == 0).all()


@pytest.mark.parametrize("tile_idx", range(9))
def test_remap_assigns_to_correct_cell(tile_idx):
    cfg = TileConfig(grid=9)
    lay = MosaicLayout(cfg)
    r, c = divmod(tile_idx, cfg.cols)
    x0, y0 = lay.origin(r, c)
    box = np.array([[x0 + 100, y0 + 50, x0 + 200, y0 + 180, 0.9, 0.0]], np.float32)
    per = lay.remap(box, n_tiles=9)
    for t, b in enumerate(per):
        if t == tile_idx:
            assert len(b) == 1
            np.testing.assert_allclose(b[0, :4], [100, 50, 200, 180], atol=1e-4)
        else:
            assert len(b) == 0


def test_remap_clips_to_cell():
    cfg = TileConfig(grid=9)
    lay = MosaicLayout(cfg)
    # box centered in cell 0 but extending past its right edge -> clipped to cell width
    x0, y0 = lay.origin(0, 0)
    box = np.array([[x0 + 10, y0 + 10, x0 + cfg.cell_width + 100, y0 + 100, 0.8, 1.0]],
                   np.float32)
    per = lay.remap(box, n_tiles=9)
    assert per[0][0, 2] <= cfg.cell_width
    assert per[0][0, 5] == 1.0  # class preserved


def test_remap_respects_n_tiles():
    cfg = TileConfig(grid=9)
    lay = MosaicLayout(cfg)
    r, c = divmod(8, cfg.cols)
    x0, y0 = lay.origin(r, c)
    box = np.array([[x0 + 10, y0 + 10, x0 + 50, y0 + 50, 0.7, 0.0]], np.float32)
    per = lay.remap(box, n_tiles=4)  # cell 8 not a real frame
    assert len(per) == 4
    assert all(len(b) == 0 for b in per)


def test_remap_empty():
    cfg = TileConfig(grid=9)
    lay = MosaicLayout(cfg)
    per = lay.remap(np.zeros((0, 6), np.float32), n_tiles=9)
    assert len(per) == 9 and all(b.shape == (0, 6) for b in per)


def test_remap_drops_slivers():
    cfg = TileConfig(grid=9)
    lay = MosaicLayout(cfg)
    x0, y0 = lay.origin(0, 0)
    box = np.array([[x0 + 10, y0 + 10, x0 + 11, y0 + 50, 0.9, 0.0]], np.float32)  # 1px wide
    per = lay.remap(box, n_tiles=9, min_side=2.0)
    assert len(per[0]) == 0
