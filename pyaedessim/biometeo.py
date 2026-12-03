"""
BioMeteo: merges a :class:`MeteoData` series with a :class:`BioContainer`
to produce the daily environmental series consumed by the population ODE
(:mod:`pyaedessim.ode_model`).

Port of ``R/biometeo.r``. The evaporation sub-model
(``evaporation_params`` / ``R/psychro_function.r``) is NOT ported yet --
``tot_evap`` is left as ``None``; it is not used by ``biomodel.r`` itself,
only by downstream reporting, so this does not affect population dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .container import BioContainer
from .daylength import day_length
from .diapause import diapause_emergency, diapause_induction, DiapauseInductionModel
from .meteo import MeteoData, drydaycons, weigthdry


@dataclass
class BioMeteo:
    tmed_est: np.ndarray
    twater_est: np.ndarray
    tmin_est: np.ndarray
    prec: np.ndarray
    rhum: np.ndarray
    daylength: np.ndarray
    dates: pd.DatetimeIndex
    ndays: int
    d_emergency: np.ndarray
    d_induction: np.ndarray
    datemax: int
    bounddays: int
    varjd: int
    prevdrydays: Optional[np.ndarray] = None
    weight_dry: Optional[np.ndarray] = None
    tot_evap: Optional[np.ndarray] = None  # not yet ported, see module docstring

    @classmethod
    def build(
        cls,
        meteo: MeteoData,
        container: BioContainer,
        startday: int = 1,
        delta_tmax: float = 0.0,
        delta_tmin: float = 0.0,
        delta_tmed: float = 0.0,
        tresh_rain: float = 4.0,
        weigth_k: float = 5.0,
        cpp_min: float = 11.5,
        datemax: int = 110,
        bounddays: int = 10,
        varjd: int = 10,
        truncated: bool = False,
        diapause_induction_model: Optional[DiapauseInductionModel] = None,
        require_rain: bool = False,
        rain_window_days: int = 7,
    ) -> "BioMeteo":
        """Build a BioMeteo series starting at ``startday`` (1-indexed, as
        in the R original) of ``meteo``.

        Parameters
        ----------
        require_rain, rain_window_days : optional springtime-hatching
            rain gate for diapause emergence -- see
            :func:`pyaedessim.diapause.diapause_emergency`. Off by
            default (``require_rain=False``), matching the original
            R behaviour (photoperiod/temperature-driven Gaussian only,
            no rainfall dependency).
        """
        if meteo.ndays < 1:
            raise ValueError("Time series is empty.")
        start_idx = startday - 1  # convert to 0-indexed

        tmax = meteo.tmax[start_idx:] + delta_tmax
        tmin = meteo.tmin[start_idx:] + delta_tmin
        tmed = meteo.tmed[start_idx:] + delta_tmed
        urel = meteo.urel[start_idx:]
        prec = meteo.prec[start_idx:]
        dates = pd.DatetimeIndex(meteo.dates[start_idx:])

        day_len = day_length(dates, container.lon, container.lat).daylength

        w_tmed = container.watermodel.predict(day_len, tmed, tmin)
        w_tmed = np.array(w_tmed, dtype=float, copy=True)
        nan_mask = np.isnan(w_tmed)
        w_tmed[nan_mask] = tmed[nan_mask]

        emerg = diapause_emergency(
            dates, container.lon, container.lat, cpp_min, datemax, bounddays, varjd, truncated,
            precip=prec, require_rain=require_rain, rain_window_days=rain_window_days,
        )
        induct = diapause_induction(dates, container.lon, container.lat, diapause_induction_model)

        prevdrydays = None
        weight_dry = None
        if meteo.perc_missing_data < 20:
            prevdrydays = drydaycons(prec, tresh_rain)
            weight_dry = weigthdry(prevdrydays, weigth_k)

        return cls(
            tmed_est=tmed,
            twater_est=w_tmed,
            tmin_est=tmin,
            prec=prec,
            rhum=urel,
            daylength=day_len,
            dates=dates,
            ndays=len(dates),
            d_emergency=emerg.emergency,
            d_induction=induct,
            datemax=datemax,
            bounddays=bounddays,
            varjd=varjd,
            prevdrydays=prevdrydays,
            weight_dry=weight_dry,
        )

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "dates": self.dates,
                "tmed": self.tmed_est,
                "tmedwater": self.twater_est,
                "tmin": self.tmin_est,
                "rhum": self.rhum,
                "daylength": self.daylength,
                "d_emergency": self.d_emergency,
                "d_induction": self.d_induction,
            }
        ).set_index("dates")
