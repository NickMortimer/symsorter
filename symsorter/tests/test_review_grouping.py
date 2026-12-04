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
