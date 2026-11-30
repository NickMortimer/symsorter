from symsorter.slices.grid import GridSearch, grid_tiles, tile_offsets


def test_offsets_for_624_overlap_and_cover():
    assert tile_offsets(624) == [0, 200, 400]
    tiles = grid_tiles(624)
    assert len(tiles) == 9
    assert tiles[0] == (0, 0, 224, 224) and tiles[1] == (200, 0, 424, 224)
    assert tiles[3] == (0, 200, 224, 424) and tiles[8] == (400, 400, 624, 624)


def test_small_slice_is_one_tile():
    assert tile_offsets(100) == [0]
    assert grid_tiles(100) == [(0, 0, 100, 100)]
    assert tile_offsets(224) == [0]


def test_other_sizes_keep_overlap_and_end_flush():
    for size in (300, 448, 640, 1000):
        offs = tile_offsets(size)
        assert offs[0] == 0 and offs[-1] + 224 == size
        assert all(b - a <= 200 for a, b in zip(offs, offs[1:]))


def test_step_cycles_through_tiles_then_overview():
    g = GridSearch(624)
    assert g.current is None
    g.step(1)
    assert g.current == 0
    for want in range(1, 9):
        g.step(1)
        assert g.current == want
    g.step(1)
    assert g.current is None
    g.step(1)
    assert g.current == 0
    g.step(-1)
    assert g.current is None
    g.step(-1)
    assert g.current == 8


def test_seen_and_done():
    g = GridSearch(624)
    g.mark_seen()  # overview marks nothing
    assert not g.done and g.count_seen == 0
    for _ in range(9):
        g.step(1)
        g.mark_seen()
    assert g.current == 8
    assert g.done and g.count_seen == 9


def test_toggle_overview_returns_to_tile():
    g = GridSearch(624)
    g.toggle_overview()
    assert g.current == 0
    g.step(1); g.step(1)
    g.toggle_overview()
    assert g.current is None
    g.toggle_overview()
    assert g.current == 2
