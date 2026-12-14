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
