"""
Dynamic container water balance: rain refill + evaporation loss.

Not part of the original rAedesSim R package (which assumes a container
is always at ``frac_init_vol`` capacity -- see ``biocontainer.r``, and the
never-ported ``psychro_function.r`` for the full evaporation model this
package would have used). This module is a pragmatic, simplified bucket
model added to let hatching and larval-density inhibition respond to
*actual* container wetness rather than an assumed-constant fill level --
in particular, to capture the real biological mechanism where
non-diapause eggs laid above the waterline do not hatch until a rain
event re-floods the container (see :mod:`pyaedessim.ode_model`, which
gates the egg-hatching rate on this module's output).

This is NOT a validated hydrological model. The evaporation term in
particular (:func:`default_evaporation_mm`) is a rough placeholder
(roughly 0-2.5 mm/day scaling with temperature, loosely in the ballpark
of small open-water pan evaporation) standing in for the real
psychrometric calculation the R package never implemented. Replace it if
you have real evaporation estimates for your container/site.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd


def default_evaporation_mm(tmed: float) -> float:
    """Rough placeholder daily evaporation (mm) from an open water
    surface, increasing with temperature. NOT a validated formula --
    see module docstring.
    """
    return max(0.08 * (tmed - 5.0), 0.0)


@dataclass
class WaterBalance:
    """Daily container water volume (mL), from a simple bucket model:
    ``volume[t] = clip(volume[t-1] - evaporation(t) + rain_input(t), 0, capacity)``.
    """

    volume: np.ndarray  # mL, one value per simulated day
    dates: pd.DatetimeIndex

    @classmethod
    def simulate(
        cls,
        dates: pd.DatetimeIndex,
        tmed: np.ndarray,
        precip: np.ndarray,
        capacity_ml: float,
        catchment_area_cm2: float,
        initial_fraction: float = 1.0,
        min_fraction: float = 0.0,
        evaporation_fn: Optional[Callable[[float], float]] = None,
    ) -> "WaterBalance":
        """
        Parameters
        ----------
        dates : daily DatetimeIndex.
        tmed : daily mean air temperature (deg C), same length as ``dates``.
        precip : daily precipitation (mm), same length as ``dates``.
        capacity_ml : maximum container volume (mL).
        catchment_area_cm2 : area (cm^2) over which rainfall is collected
            into the container (roughly the container's open top area;
            ``BioContainer.base_area`` is a reasonable default).
        initial_fraction : starting fill level as a fraction of
            ``capacity_ml`` (0-1).
        min_fraction : residual water floor as a fraction of
            ``capacity_ml`` (0-1); evaporation never draws the volume
            below this. Default 0 (a container can fully dry out), which
            is appropriate for small open recipients. For storm drains /
            manholes ("tombini"), which retain a permanent trapped-water
            sump even in dry weather, set e.g. ``min_fraction=0.10``:
            the container then never triggers the dry-container
            hatching-block gate in :func:`pyaedessim.ode_model.biomodel_step`
            (since it never gets that dry), but the *smaller* residual
            volume during dry spells concentrates any surviving larvae,
            so the density-dependent inhibition brake (``flag_inib``)
            engages more readily instead -- the biologically appropriate
            mechanism for a site that retains water but can still get
            crowded.
        evaporation_fn : callable(tmed) -> daily evaporation (mm).
            Defaults to :func:`default_evaporation_mm`.
        """
        evaporation_fn = evaporation_fn or default_evaporation_mm
        tmed = np.asarray(tmed, dtype=float)
        precip = np.asarray(precip, dtype=float)
        n = len(dates)
        min_volume_ml = min_fraction * capacity_ml

        volume = np.empty(n)
        v = capacity_ml * initial_fraction
        # mm of rain over catchment_area_cm2 -> mL: 1 mm = 0.1 cm depth,
        # so volume_mL = depth_cm * area_cm2 = (mm * 0.1) * area_cm2
        for i in range(n):
            rain_in_ml = precip[i] * 0.1 * catchment_area_cm2
            evap_ml = evaporation_fn(tmed[i]) * 0.1 * catchment_area_cm2
            v = min(max(v - evap_ml + rain_in_ml, min_volume_ml), capacity_ml)
            volume[i] = v

        return cls(volume=volume, dates=pd.DatetimeIndex(dates))

    def to_series(self) -> pd.Series:
        return pd.Series(self.volume, index=self.dates, name="water_volume_ml")
