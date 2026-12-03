"""
Astronomical day length calculation.

Port of ``R/day_length.r``.

Reference: Teets, D.A. 2003. Predicting sunrise and sunset times.
The College Mathematics Journal 34(4):317-321.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from typing import Iterable, Sequence, Union

import numpy as np
import pandas as pd

DateLike = Union[str, date, datetime, pd.Timestamp]


@dataclass
class DayLengthResult:
    sunrise: np.ndarray
    sunset: np.ndarray
    daylength: np.ndarray


def day_length(
    dates: Union[DateLike, Sequence[DateLike]],
    lon: float = 11.10,
    lat: float = 43.77,
) -> DayLengthResult:
    """Compute sunrise, sunset (decimal local hours) and day length (hours).

    Parameters
    ----------
    dates : a single date or a sequence of dates (any type parseable by
        ``pandas.to_datetime``).
    lon : geographical longitude in decimal degrees (negative == West).
    lat : geographical latitude in decimal degrees.

    Returns
    -------
    DayLengthResult
        Arrays of sunrise, sunset (decimal hours) and day length (hours),
        one value per input date.

    Notes
    -----
    This mirrors the R implementation exactly, including its simplified
    "day-length" timezone correction based purely on longitude
    (``timezonec = -4*(abs(lon) %% 15) * sign(lon)``) rather than a real
    IANA timezone lookup -- kept for numerical parity with rAedesSim.
    """
    dt_index = pd.to_datetime(np.atleast_1d(np.array(dates, dtype=object)))
    d = dt_index.dayofyear.to_numpy(dtype=float)

    def rad(x: float) -> float:
        return math.pi * x / 180.0

    earth_radius = 6378.0  # km
    epsilon = rad(23.45)
    lat_rad = rad(lat)
    timezonec = -4 * (abs(lon) % 15) * np.sign(lon)
    sun_distance = 149_598_000.0  # km, mean earth-sun distance

    theta = 2 * math.pi / 365.25 * (d - 80)
    z_s = sun_distance * np.sin(theta) * math.sin(epsilon)
    r_p = np.sqrt(sun_distance**2 - z_s**2)
    t0 = 1440 / (2 * math.pi) * np.arccos(
        (earth_radius - z_s * math.sin(lat_rad)) / (r_p * math.cos(lat_rad))
    )
    t_hat = t0 + 5  # empirical adjustment for the radius of the sun
    n = (
        720
        - 10 * np.sin(4 * math.pi * (d - 80) / 365.25)
        + 8 * np.sin(2 * math.pi * d / 365.25)
    )

    sunrise = (n - t_hat + timezonec) / 60
    sunset = (n + t_hat + timezonec) / 60
    daylength = sunset - sunrise

    return DayLengthResult(sunrise=sunrise, sunset=sunset, daylength=daylength)
