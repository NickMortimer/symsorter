"""Ground cells, looks, animal clusters, strata, and the predictor score."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from symsorter.blind.cells import (
    MARGIN_PX, SLICE_PX, WINDOW_PX, Look, build_cells, cell_side, cluster_animals,
    predictor, strata,
)
from symsorter.blind.exifpose import flights
from symsorter.blind.marks import Mark
from symsorter.review.pose import project, unproject
from symsorter.tests.blind_fixtures import make_survey, separated_turtles


def test_cell_side_from_gsd():
    poses, *_ = make_survey(n_lines=1, frames_per_line=3)
    stems = sorted(poses, key=lambda stem: poses[stem].time)
    # Unequal heights, and fy deliberately not fx, so only median(h / fx) passes.
    heights = (40.0, 60.0, 200.0)
    poses = {
        stem: replace(poses[stem], h=h, fy=999.0)
        for stem, h in zip(stems, heights)
    }
    gsds = [pose.h / pose.fx for pose in poses.values()]
    assert cell_side(poses) == pytest.approx(SLICE_PX * float(np.median(gsds)))


def test_every_covered_cell_has_full_window():
    assert (SLICE_PX, MARGIN_PX, WINDOW_PX) == (624, 64, 752)
    poses, wh, _marks, _dets = make_survey()
    side = cell_side(poses)
    covered, n_uncovered = build_cells(poses, wh, side)
    assert covered
    assert n_uncovered > 0
    for (i, j), look in covered.items():
        width, height = wh[look.frame]
        pose = poses[look.frame]
        centre = unproject(pose, (i + 0.5) * side, (j + 0.5) * side)
        assert (look.u, look.v) == pytest.approx(centre)
        x0, y0 = look.window()
        assert (x0, y0) == (round(look.u) - 376, round(look.v) - 376)
        assert x0 >= 0 and y0 >= 0
        assert x0 + WINDOW_PX <= width and y0 + WINDOW_PX <= height
        for east, north in _corners(i, j, side):
            u, v = unproject(pose, east, north)
            assert MARGIN_PX <= u <= width - MARGIN_PX
            assert MARGIN_PX <= v <= height - MARGIN_PX


def test_look_is_most_nadir():
    poses, wh, _marks, _dets = make_survey()
    side = cell_side(poses)
    covered, n_uncovered = build_cells(poses, wh, side)
    expected, n_expected = _spec_cells(poses, wh, side)
    assert n_uncovered == n_expected
    assert set(covered) == set(expected)
    for cell, look in covered.items():
        frame, u, v = expected[cell]
        assert look.frame == frame
        assert (look.u, look.v) == pytest.approx((u, v))


def test_tie_goes_to_earliest_frame():
    poses, wh, _marks, _dets = make_survey(n_lines=1, frames_per_line=1)
    early = next(iter(poses.values()))
    # Name sorts before the real stem, so a stem tie-break would pick it.
    late = replace(early, stem="A_late", time=early.time + 10.0)
    poses = {early.stem: early, late.stem: late}
    wh = {early.stem: wh[early.stem], late.stem: wh[early.stem]}
    side = cell_side(poses)
    covered, _n = build_cells(poses, wh, side)
    assert covered
    width, height = wh[early.stem]
    for (i, j), look in covered.items():
        assert look.frame == early.stem
        east, north = (i + 0.5) * side, (j + 0.5) * side
        ue, ve = unproject(early, east, north)
        ul, vl = unproject(late, east, north)
        dist_early = math.hypot(ue - width / 2.0, ve - height / 2.0)
        dist_late = math.hypot(ul - width / 2.0, vl - height / 2.0)
        assert dist_early == pytest.approx(dist_late)


def test_repeat_marks_cluster_to_one_animal():
    turtle, _other = separated_turtles()
    poses, _wh, marks, _dets = make_survey(turtles=[turtle])
    assert len(marks) == 3
    assert len({mark.frame for mark in marks}) == 3
    # A non-turtle on the same frames must not become an animal or join one.
    extra = Mark(marks[0].frame, "dugong", 10.0, 10.0, "not-a-turtle")
    animals = cluster_animals(marks + [extra], poses, flights(poses), cell_side(poses))
    assert len(animals) == 1
    animal = animals[0]
    assert len(animal.marks) == 3
    assert {mark.mark_id for mark in animal.marks} == {mark.mark_id for mark in marks}
    assert animal.x == pytest.approx(turtle[0])
    assert animal.y == pytest.approx(turtle[1])
    assert animal.cell == (math.floor(animal.x / cell_side(poses)),
                           math.floor(animal.y / cell_side(poses)))
    assert animal.split is False


def test_two_turtles_far_apart_two_animals():
    pair = separated_turtles()
    poses, _wh, marks, _dets = make_survey(turtles=pair)
    side = cell_side(poses)
    animals = cluster_animals(marks, poses, flights(poses), side)
    assert len(animals) == 2
    assert all(len(animal.marks) == 3 for animal in animals)
    assert math.hypot(animals[0].x - animals[1].x, animals[0].y - animals[1].y) > side / 2
    assert animals[0].cell != animals[1].cell


def test_strata_m_n_r():
    turtle = (5, 5)
    neighbours = [
        (5 + di, 5 + dj)
        for di in (-1, 0, 1)
        for dj in (-1, 0, 1)
        if (di, dj) != (0, 0)
    ]
    assert len(neighbours) == 8
    excluded_neighbour = (6, 6)
    assert excluded_neighbour in neighbours
    far = (0, 0)
    also_excluded = (9, 9)
    covered = {turtle, far, also_excluded, *neighbours}
    # The turtle cell is listed as excluded and must stay M anyway.
    excluded = {turtle, excluded_neighbour, also_excluded}
    out = strata(covered, excluded, {turtle})
    assert out[turtle] == "M"
    assert excluded_neighbour not in out
    assert also_excluded not in out
    for cell in neighbours:
        if cell == excluded_neighbour:
            continue
        assert out[cell] == "N"
    assert out[far] == "R"
    assert set(out) == (covered - excluded) | {turtle}


def test_predictor_max_inside_window_only():
    look = Look("frame", 500.4, 480.6)
    x0, y0 = look.window()
    assert (x0, y0) == (round(500.4) - 376, round(480.6) - 376)
    on_corner = [x0, y0, x0, y0, 0.4]
    inside = [x0 + 10, y0 + 10, x0 + 30, y0 + 40, 0.8]
    # Centre sits on the far edge of the half-open window.
    on_far_edge = [x0 + WINDOW_PX, y0, x0 + WINDOW_PX, y0 + 10, 0.95]
    outside = [0.0, 0.0, 2.0, 2.0, 0.99]
    assert predictor(look, [on_corner, outside, on_far_edge, inside]) == pytest.approx(0.8)
    assert predictor(look, [outside, on_far_edge]) == 0
    assert predictor(look, []) == 0


def _corners(i: int, j: int, side: float):
    return (
        (i * side, j * side),
        ((i + 1) * side, j * side),
        (i * side, (j + 1) * side),
        ((i + 1) * side, (j + 1) * side),
    )


def _spec_cells(poses, wh, side):
    """Covered looks and the uncovered count, straight from the spec.

    A cell is covered when the 752 window about its centre pixel lies in the
    image and every corner lands at least 64 px inside. The look is the
    covering frame whose centre pixel is closest to the image centre; ties
    go to the earliest frame, then the stem. Uncovered cells have their
    centre inside some footprint but fail that test.
    """
    candidates = set()
    for stem, pose in poses.items():
        width, height = wh[stem]
        pts = []
        for u, v in ((0.0, 0.0), (width, 0.0), (width, height), (0.0, height)):
            try:
                pts.append(project(pose, u, v))
            except ValueError:
                continue
        if not pts:
            continue
        pad = side
        e0 = min(p[0] for p in pts) - pad
        e1 = max(p[0] for p in pts) + pad
        n0 = min(p[1] for p in pts) - pad
        n1 = max(p[1] for p in pts) + pad
        for i in range(math.floor(e0 / side), math.floor(e1 / side) + 1):
            for j in range(math.floor(n0 / side), math.floor(n1 / side) + 1):
                candidates.add((i, j))

    covered = {}
    seen = set()
    for i, j in candidates:
        best = None
        for stem, pose in poses.items():
            width, height = wh[stem]
            centre_e = (i + 0.5) * side
            centre_n = (j + 0.5) * side
            try:
                u, v = unproject(pose, centre_e, centre_n)
            except ValueError:
                continue
            if 0.0 <= u < width and 0.0 <= v < height:
                seen.add((i, j))
            else:
                continue
            x0, y0 = round(u) - 376, round(v) - 376
            if x0 < 0 or y0 < 0 or x0 + 752 > width or y0 + 752 > height:
                continue
            if not _corners_spared(pose, width, height, i, j, side):
                continue
            dist = math.hypot(u - width / 2.0, v - height / 2.0)
            rank = (dist, pose.time, stem)
            if best is None or rank < best[0]:
                best = (rank, u, v)
        if best is not None:
            (_dist, _time, stem), u, v = best
            covered[(i, j)] = (stem, u, v)
    return covered, len(seen - covered.keys())


def _corners_spared(pose, width, height, i, j, side) -> bool:
    for east, north in _corners(i, j, side):
        try:
            u, v = unproject(pose, east, north)
        except ValueError:
            return False
        if u < 64 or v < 64 or u > width - 64 or v > height - 64:
            return False
    return True
