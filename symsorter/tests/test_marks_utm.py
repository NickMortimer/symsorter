import pytest

from symsorter.marks.utm import to_utm, utm_epsg, utm_zone


@pytest.mark.parametrize("lat, lon, zone, e, n, crs", [
    (0.0, 126.0, 52, 166021.443, 0.000, "EPSG:32652"),
    (43.642567, -79.387139, 17, 630084.301, 4833438.586, "EPSG:32617"),
    (-33.8568, 151.2153, 56, 334900.570, 6252288.753, "EPSG:32756"),
    (-20.0, 118.5, 50, 656921.667, 7787816.036, "EPSG:32750"),
    (-8.5, 125.9, 51, 819307.464, 9059230.509, "EPSG:32751"),
])
def test_known_points(lat, lon, zone, e, n, crs):
    assert utm_zone(lon) == zone
    got_e, got_n, got_crs = to_utm(lat, lon)
    assert abs(got_e - e) < 0.005 and abs(got_n - n) < 0.005 and got_crs == crs


def test_central_meridian_is_500000():
    assert abs(to_utm(-20.0, 117.0)[0] - 500000.0) < 1e-6


def test_a_fixed_zone_is_honoured():
    assert to_utm(-20.0, 119.99, zone=50)[2] == "EPSG:32750"
    assert to_utm(-20.0, 120.01, zone=50)[2] == "EPSG:32750"


def test_epsg_codes():
    assert utm_epsg(5, False) == "EPSG:32605"
    assert utm_epsg(56, True) == "EPSG:32756"


@pytest.mark.parametrize("lat, lon", [(85.0, 0.0), (0.0, 181.0), (float("nan"), 0.0)])
def test_out_of_range_is_refused_without_echoing_the_value(lat, lon):
    with pytest.raises(ValueError) as e:
        to_utm(lat, lon)
    assert not any(ch.isdigit() for ch in str(e.value))


# Points in both hemispheres, on both sides of their zone's central meridian.
@pytest.mark.parametrize("lat, lon, zone", [
    (-22.0, 113.9, 49), (-22.0, 108.2, 49), (35.0, 140.5, 54),
    (35.0, 136.1, 53), (-45.0, 170.9, 59), (60.0, 9.0, 32), (10.0, -80.5, 17),
    (-20.0, 117.0, 50),
])
def test_convergence_matches_to_utm_numerically(lat, lon, zone):
    import math
    from symsorter.marks.utm import grid_convergence
    step = 0.001
    e1, n1, _ = to_utm(lat - step / 2, lon, zone=zone)
    e2, n2, _ = to_utm(lat + step / 2, lon, zone=zone)
    true_north_in_grid = math.degrees(math.atan2(e2 - e1, n2 - n1))
    assert true_north_in_grid == pytest.approx(
        -grid_convergence(lat, lon, zone), abs=1e-4)


def test_convergence_is_zero_on_the_central_meridian():
    from symsorter.marks.utm import grid_convergence
    assert grid_convergence(-20.0, 117.0, 50) == 0.0
