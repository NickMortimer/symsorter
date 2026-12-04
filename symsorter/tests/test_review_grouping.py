import pytest

from symsorter.review.grouping import Look, flight_lines, group_looks
from symsorter.review.pose import Pose, project, read_pose_csv
from symsorter.tests.review_fixtures import synthetic_line, synthetic_two_lines


def test_project_nadir_centre_and_axes():
    p = Pose("a", 1000.0, 2000.0, 50.0, 0.0, 0.0, 0.0, 1000.0, 1000.0, 500.0, 400.0, 0, 0, 0, 0.0)
    assert project(p, 500, 400) == pytest.approx((1000.0, 2000.0))
    e, n = project(p, 600, 400)                      # right of centre, heading north -> east
    assert e == pytest.approx(1005.0) and n == pytest.approx(2000.0)
    e, n = project(p, 500, 300)                      # image top faces north
    assert n == pytest.approx(2005.0)


def test_project_heading_east_and_distortion_roundtrip():
    p = Pose("a", 0.0, 0.0, 50.0, 90.0, 0.0, 0.0, 1000.0, 1000.0, 500.0, 400.0, 0.1, 0.0, 0.0, 0.0)
    e, n = project(p, 500, 300)                      # top faces east
    assert e > 0 and n == pytest.approx(0.0, abs=1e-9)
    # distorted pixel of an undistorted ray at x=0.2: r*(1+k1 r^2)
    xd = 0.2 * (1 + 0.1 * 0.2**2)
    e, n = project(p, 500 + 1000 * xd, 400)          # right of centre, heading east -> south
    assert n == pytest.approx(-10.0, abs=1e-6)


def test_read_pose_csv(tmp_path):
    f = tmp_path / "pose.csv"
    f.write_text("image,easting,northing,h,yaw,tilt,roll,fx,fy,cx,cy,time\n"
                 "IMG_1.JPG,1,2,50,0,0,0,1000,1000,500,400,2020-01-01T00:00:02Z\n"
                 "IMG_2,1,2,50,0,0,0,1000,1000,500,400,12.5\n")
    d = read_pose_csv(f)
    assert set(d) == {"IMG_1", "IMG_2"} and d["IMG_2"].time == 12.5 and d["IMG_1"].k1 == 0.0
    assert d["IMG_1"].time - 2 == pytest.approx(1577836800.0)


def test_flights_and_lines():
    poses, _ = synthetic_two_lines()
    fl = flight_lines(poses)
    assert len({f for f, _, _ in fl.values()}) == 1
    assert fl["u0"][1] == fl["u3"][1] != fl["d0"][1] == fl["d3"][1]
    assert [fl[s][2] for s in ("u0", "u3", "d0", "d3")] == [0, 3, 4, 7]


def test_group_links_consecutive_photos_and_splits_same_photo():
    poses, looks = synthetic_line(n_photos=4, step=14.0, objects=[(0, 0), (1.5, 0)])
    g = group_looks(looks, flight_lines(poses))
    turtle = {g[l.id] for l in looks if l.id.endswith("#0")}
    rock = {g[l.id] for l in looks if l.id.endswith("#1")}
    assert len(turtle) == 1 and len(rock) == 1 and turtle != rock


def test_two_lines_are_never_one_group():
    poses, looks = synthetic_two_lines()             # second line flies back over the same object
    g = group_looks(looks, flight_lines(poses))
    assert len(set(g.values())) == 2


def test_gate_and_unknown_photo():
    lines = {"a": (0, 0, 0), "b": (0, 0, 1)}
    looks = [Look("1", "a", 0, 0, 1.0), Look("2", "b", 10, 0, 1.0), Look("3", "zz", 0, 0, 1.0)]
    g = group_looks(looks, lines)
    assert g["1"] != g["2"] and g["3"].startswith("none/")


# --- flight lines: axis, hover, breaks ---------------------------------------------------------

import numpy as np


def _pose(stem, e, n, t):
    return Pose(stem, e, n, 50.0, 0.0, 0.0, 0.0, 1000.0, 1000.0, 500.0, 400.0, 0, 0, 0, t)


def _serpentine(north_south: bool, n_lines=4, n_photos=10, jitter=0.5, seed=0):
    """Lines 30 m apart, photos 14 m apart and 2 s apart throughout (turns included), so only the
    geometry can split lines. Positions jittered by up to +-jitter m."""
    rng = np.random.default_rng(seed)
    poses, t = {}, 0.0
    for k in range(n_lines):
        for i in range(n_photos):
            along = i * 14.0 if k % 2 == 0 else (n_photos - 1 - i) * 14.0
            across = k * 30.0
            de, dn = rng.uniform(-jitter, jitter, 2)
            e, n = (across, along) if north_south else (along, across)
            s = f"L{k}_{i}"
            poses[s] = _pose(s, e + de, n + dn, t)
            t += 2.0
    return poses


@pytest.mark.parametrize("north_south", [True, False])
@pytest.mark.parametrize("seed", range(10))
def test_serpentine_lines_found_for_any_axis(north_south, seed):
    fl = flight_lines(_serpentine(north_south, seed=seed))
    lines = {}
    for s, (f, ln, _) in fl.items():
        lines.setdefault(ln, set()).add(s.split("_")[0])
    assert len(lines) == 4 and all(len(v) == 1 for v in lines.values())
    assert len({f for f, _, _ in fl.values()}) == 1


def test_hover_is_not_a_reversal():
    ns = [0.0, 14.0, 28.0, 28.0, 28.0, 42.0, 56.0]   # two photos taken without moving
    poses = {f"h{i}": _pose(f"h{i}", 0.0, n, 2.0 * i) for i, n in enumerate(ns)}
    fl = flight_lines(poses)
    assert len({ln for _, ln, _ in fl.values()}) == 1


def test_reversal_without_time_gap_starts_a_new_line():
    ns = [0.0, 14.0, 28.0, 42.0, 28.0, 14.0, 0.0]    # back down the same track, 2 s steps
    poses = {f"r{i}": _pose(f"r{i}", 0.0, n, 2.0 * i) for i, n in enumerate(ns)}
    fl = flight_lines(poses)
    assert fl["r0"][1] == fl["r3"][1] != fl["r4"][1] == fl["r6"][1]


def test_sideways_step_starts_a_new_line():
    pts = [(0, 0), (0, 14), (0, 28), (30, 28), (30, 42), (30, 56)]   # 2 s steps, no time gap
    poses = {f"s{i}": _pose(f"s{i}", e, n, 2.0 * i) for i, (e, n) in enumerate(pts)}
    fl = flight_lines(poses)
    assert fl["s0"][1] == fl["s2"][1] != fl["s3"][1] == fl["s5"][1]


def test_gap_over_60s_starts_a_new_flight():
    ts = [0.0, 2.0, 4.0, 65.0, 67.0]
    poses = {f"f{i}": _pose(f"f{i}", 0.0, 14.0 * i, t) for i, t in enumerate(ts)}
    fl = flight_lines(poses)
    assert fl["f0"][0] == fl["f2"][0] != fl["f3"][0] == fl["f4"][0]
    assert fl["f2"][1] != fl["f3"][1]
    ts = [0.0, 2.0, 4.0, 63.0, 65.0]                 # 59 s: same flight, new line (> 8 s)
    poses = {f"f{i}": _pose(f"f{i}", 0.0, 14.0 * i, t) for i, t in enumerate(ts)}
    fl = flight_lines(poses)
    assert fl["f0"][0] == fl["f4"][0] and fl["f2"][1] != fl["f3"][1]


# --- max_gap counts real photos -----------------------------------------------------------------

def test_max_gap_counts_photo_numbers_not_photos_with_looks():
    lines = {"a": (0, 0, 0), "b": (0, 0, 7)}       # seven photos apart, none between have looks
    g = group_looks([Look("1", "a", 0, 0, 1.0), Look("2", "b", 0, 0, 1.0)], lines)
    assert g["1"] != g["2"]


def test_max_gap_one_missed_photo_keeps_track_two_split():
    lines = {s: (0, 0, k) for k, s in enumerate("abcdef")}
    g = group_looks([Look("1", "a", 0, 0, 1.0), Look("2", "c", 0.5, 0, 1.0)], lines)
    assert g["1"] == g["2"]                          # missed in b only
    g = group_looks([Look("1", "a", 0, 0, 1.0), Look("2", "d", 0.5, 0, 1.0)], lines)
    assert g["1"] != g["2"]                          # missed in b and c
    g = group_looks([Look("1", "a", 0, 0, 1.0), Look("2", "d", 0.5, 0, 1.0)], lines, max_gap=2)
    assert g["1"] == g["2"]


# --- pose csv errors ----------------------------------------------------------------------------

POSE_HEAD = "image,easting,northing,h,yaw,tilt,roll,fx,fy,cx,cy,time\n"
POSE_ROW = "{img},1,2,50,{yaw},0,0,1000,1000,500,400,{t}\n"


def test_pose_csv_bad_cell_names_line_and_column(tmp_path):
    f = tmp_path / "pose.csv"
    f.write_text(POSE_HEAD + POSE_ROW.format(img="a.jpg", yaw=0, t=1)
                 + POSE_ROW.format(img="b.jpg", yaw="north", t=2))
    with pytest.raises(ValueError, match=r"pose\.csv line 3.*'yaw'"):
        read_pose_csv(f)
    f.write_text(POSE_HEAD + POSE_ROW.format(img="a.jpg", yaw=0, t="yesterday"))
    with pytest.raises(ValueError, match=r"pose\.csv line 2.*'time'"):
        read_pose_csv(f)
    f.write_text(POSE_HEAD + "a.jpg,1,2,50,0,0,0,1000,,500,400,1\n")   # empty fy
    with pytest.raises(ValueError, match=r"pose\.csv line 2.*'fy'"):
        read_pose_csv(f)


def test_pose_csv_bad_optional_k_cell_names_line(tmp_path):
    f = tmp_path / "pose.csv"
    f.write_text(POSE_HEAD.replace("time", "time,k1")
                 + POSE_ROW.format(img="a.jpg", yaw=0, t=1).rstrip("\n") + ",x\n")
    with pytest.raises(ValueError, match=r"line 2.*'k1'"):
        read_pose_csv(f)


def test_pose_csv_duplicate_stem_named(tmp_path):
    f = tmp_path / "pose.csv"
    f.write_text(POSE_HEAD + POSE_ROW.format(img="IMG_7.JPG", yaw=0, t=1)
                 + POSE_ROW.format(img="IMG_7", yaw=0, t=2))
    with pytest.raises(ValueError, match=r"IMG_7.*line 3|line 3.*IMG_7"):
        read_pose_csv(f)


def test_pose_csv_short_row_names_line_and_does_not_echo_values(tmp_path):
    f = tmp_path / "pose.csv"
    f.write_text(POSE_HEAD + "a.jpg,612345.5x,2,50\n")
    with pytest.raises(ValueError, match=r"line 2.*'easting'") as e:
        read_pose_csv(f)
    assert "612345" not in str(e.value)
    f.write_text(POSE_HEAD + "a.jpg,1,2,50,0,0,0,1000,1000,500,400\n")   # no time cell
    with pytest.raises(ValueError, match=r"line 2.*'time'"):
        read_pose_csv(f)
