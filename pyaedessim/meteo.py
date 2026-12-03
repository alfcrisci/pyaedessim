"""
Meteorological data loading and dry-spell utilities.

Port of ``R/meteodata.r``, ``R/drydaycons.r`` and ``R/weigthdry.r``.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from typing import Optional, Union

import numpy as np
import pandas as pd

from .daylength import day_length


# ---------------------------------------------------------------------------
# Dry-spell helpers
# ---------------------------------------------------------------------------
def drydaycons(prec: np.ndarray, tresh: float = 1.0) -> np.ndarray:
    """Length of the current consecutive dry-day run for each day.

    Direct port of ``R/drydaycons.r``: wet days (prec >= tresh) are coded
    0; dry days are coded with an increasing counter (1, 2, 3, ...) within
    each consecutive dry run.

    Parameters
    ----------
    prec : daily cumulated rainfall (mm).
    tresh : rainfall threshold (mm) above which a day is considered "wet".

    Returns
    -------
    np.ndarray
        Integer array, same length as ``prec``.
    """
    prec = np.asarray(prec, dtype=float)
    binary = np.where(prec < tresh, 0, 1)  # 0 = dry, 1 = wet

    res = np.empty(len(binary), dtype=int)
    idx = 0
    for _, group in groupby(binary):
        run = list(group)
        n = len(run)
        res[idx : idx + n] = np.arange(1, n + 1)
        idx += n

    res[binary >= 1] = 0
    return res


def weigthdry(drylength: np.ndarray, tresh: float = 5.0) -> np.ndarray:
    """Exponential weight for dry-spell impact given its running length.

    Direct port of ``R/weigthdry.r``.
    """
    drylength = np.asarray(drylength, dtype=float)
    return np.round(1 - np.exp(drylength / tresh - drylength), 2)


@dataclass
class DryDayInfo:
    prevdrydays: np.ndarray
    weight_dry: np.ndarray


# ---------------------------------------------------------------------------
# Meteorological data container
# ---------------------------------------------------------------------------
@dataclass
class MeteoData:
    """Daily meteorological series for one station/location.

    Port of ``R/meteodata.r``. Loads from a ``pandas.DataFrame`` (or a CSV
    path) with at least the columns ``dates``, ``tmed``, ``rhum``; ``tmax``,
    ``tmin``, ``prec`` are optional but required by most downstream
    functions (mortality, water model, dry-spell weighting).

    Unlike the R version this does not build a ``sp``/xts object; a tidy
    ``pandas.DataFrame`` (``.frame``) is exposed instead, plus the derived
    scalar/array attributes used by :class:`pyaedessim.biometeo.BioMeteo`.
    """

    station_name: str
    lat: float
    lon: float
    elevation: float
    dates: pd.DatetimeIndex
    tmed: np.ndarray
    tmax: np.ndarray
    tmin: np.ndarray
    urel: np.ndarray
    prec: np.ndarray
    daylength: np.ndarray
    perc_missing_data: float
    ndays: int
    timezone: str = "Europe/Rome"

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        station_name: str = "unnamed",
        lat: float = 43.0,
        lon: float = 11.0,
        elevation: float = 40.0,
        timezone: str = "Europe/Rome",
        date_col: str = "dates",
    ) -> "MeteoData":
        df = df.copy()
        rename_map = {"anno": "year", "mese": "month", "giorno": "day", "urel": "rhum", "data": "dates"}
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

        required = {"tmed", "rhum"}
        missing = required - set(df.columns)
        if missing or date_col not in df.columns:
            raise ValueError(
                "Sorgente dati incompleta: servono almeno le colonne "
                f"['{date_col}', 'tmed', 'rhum'] (mancano: {sorted(missing)})."
            )

        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)

        # fill gaps in the date sequence, mirroring the R "continuity" check
        full_range = pd.date_range(df[date_col].min(), df[date_col].max(), freq="D")
        if len(full_range) != len(df):
            df = (
                pd.DataFrame({date_col: full_range})
                .merge(df, on=date_col, how="left")
            )

        for col in ("tmax", "tmin", "prec"):
            if col not in df.columns:
                df[col] = np.nan

        perc_missing = float(df[["tmed", "tmax", "tmin", "rhum", "prec"]].isna().any(axis=1).mean() * 100)

        dl = day_length(df[date_col], lon, lat).daylength

        return cls(
            station_name=station_name,
            lat=lat,
            lon=lon,
            elevation=elevation,
            dates=pd.DatetimeIndex(df[date_col]),
            tmed=df["tmed"].to_numpy(dtype=float),
            tmax=df["tmax"].to_numpy(dtype=float),
            tmin=df["tmin"].to_numpy(dtype=float),
            urel=df["rhum"].to_numpy(dtype=float),
            prec=df["prec"].to_numpy(dtype=float),
            daylength=dl,
            perc_missing_data=perc_missing,
            ndays=len(df),
            timezone=timezone,
        )

    @classmethod
    def from_csv(cls, path: str, sep: str = ",", **kwargs) -> "MeteoData":
        df = pd.read_csv(path, sep=sep)
        return cls.from_dataframe(df, **kwargs)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "dates": self.dates,
                "tmed": self.tmed,
                "tmax": self.tmax,
                "tmin": self.tmin,
                "urel": self.urel,
                "prec": self.prec,
                "daylength": self.daylength,
            }
        ).set_index("dates")
