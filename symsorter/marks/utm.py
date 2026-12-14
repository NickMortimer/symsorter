"""WGS84 latitude/longitude to UTM, standard library only.

Krueger series in the third flattening n to order n^4 (Karney 2011,
"Transverse Mercator with an accuracy of a few nanometers", eq. 35).
"""
import math
from typing import Optional, Tuple

_A = 6378137.0
_F = 1.0 / 298.257223563
_K0 = 0.9996
_FALSE_E = 500000.0
_FALSE_N = 10000000.0

_N = _F / (2.0 - _F)
_E = math.sqrt(_F * (2.0 - _F))
_AA = _A / (1.0 + _N) * (1.0 + _N ** 2 / 4.0 + _N ** 4 / 64.0)
_ALPHA = (
    _N / 2.0 - 2.0 / 3.0 * _N ** 2 + 5.0 / 16.0 * _N ** 3 + 41.0 / 180.0 * _N ** 4,
    13.0 / 48.0 * _N ** 2 - 3.0 / 5.0 * _N ** 3 + 557.0 / 1440.0 * _N ** 4,
    61.0 / 240.0 * _N ** 3 - 103.0 / 140.0 * _N ** 4,
    49561.0 / 161280.0 * _N ** 4,
)


def utm_zone(lon: float) -> int:
    """UTM zone (1 to 60) containing longitude `lon` in degrees."""
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    return min(60, max(1, zone))


def utm_epsg(zone: int, south: bool) -> str:
    return "EPSG:%d%02d" % (327 if south else 326, zone)


def to_utm(lat: float, lon: float,
           zone: Optional[int] = None) -> Tuple[float, float, str]:
    """Return (easting, northing, crs) for WGS84 `lat`, `lon` in degrees."""
    if not (math.isfinite(lat) and math.isfinite(lon)
            and abs(lat) <= 84.0 and abs(lon) <= 180.0):
        raise ValueError("latitude or longitude out of range")
    if zone is None:
        zone = utm_zone(lon)
    lon0 = 6.0 * zone - 183.0
    dlon = (lon - lon0 + 180.0) % 360.0 - 180.0
    phi = math.radians(lat)
    lam = math.radians(dlon)

    tau = math.tan(phi)
    sigma = math.sinh(_E * math.atanh(_E * tau / math.hypot(1.0, tau)))
    taup = tau * math.hypot(1.0, sigma) - sigma * math.hypot(1.0, tau)
    xip = math.atan2(taup, math.cos(lam))
    etap = math.asinh(math.sin(lam) / math.hypot(taup, math.cos(lam)))

    xi, eta = xip, etap
    for j, a in enumerate(_ALPHA, start=1):
        xi += a * math.sin(2 * j * xip) * math.cosh(2 * j * etap)
        eta += a * math.cos(2 * j * xip) * math.sinh(2 * j * etap)

    easting = _FALSE_E + _K0 * _AA * eta
    northing = _K0 * _AA * xi
    if lat < 0:
        northing += _FALSE_N
    return easting, northing, utm_epsg(zone, lat < 0)


def grid_convergence(lat: float, lon: float, zone: int) -> float:
    """Meridian convergence gamma in degrees at (lat, lon) in UTM `zone`.

    gamma = atan(tan(lon - lon0) * sin(lat)), lon0 the zone's central
    meridian. True north lies at grid bearing -gamma, so a true bearing
    becomes a grid bearing by subtracting gamma.
    """
    lon0 = 6.0 * zone - 183.0
    dlon = math.radians((lon - lon0 + 180.0) % 360.0 - 180.0)
    return math.degrees(math.atan(math.tan(dlon) * math.sin(math.radians(lat))))
