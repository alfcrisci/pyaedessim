"""
Diapause dynamics (autumnal induction / springtime emergence) and larval
hatching inhibition.

Port of ``R/diapause_induction.r``, ``R/diapause_emergency.r`` and
``R/flag_inib.r``.

References
----------
Lacour G., Chanaud L., L'Ambert G., Hance T. (2015) Seasonal Synchronization
of Diapause Phases in Aedes albopictus (Diptera: Culicidae). PLoS ONE
10(12): e0145311.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy.stats import norm, truncnorm

from .daylength import day_length, DateLike


# ---------------------------------------------------------------------------
# Larval hatching inhibition
# ---------------------------------------------------------------------------
def flag_inib(
    n_larvae: Optional[float],
    vol_water: float = 1000.0,
    critical_density: float = 72.0,
) -> int:
    """Return 1 if larval density inhibits further egg hatching, else 0.

    Direct port of ``R/flag_inib.r``.

    Parameters
    ----------
    n_larvae : current larvae count (None/NaN -> no inhibition, returns 0).
    vol_water : available water volume (same units as R default, ml).
    critical_density : critical larval density threshold.
    """
    if n_larvae is None or (isinstance(n_larvae, float) and np.isnan(n_larvae)):
        return 0
    if vol_water <= 0:
        # Container fully dry: any larvae present are already at maximal
        # (infinite) density -- treat as inhibited rather than dividing
        # by zero. Not present in the original R (which always assumed
        # a positive default vol_water); only reachable here via a
        # dynamic pyaedessim.waterbalance.WaterBalance run.
        return 1 if n_larvae > 0 else 0
    if critical_density <= n_larvae / (vol_water / 1000.0):
        return 1
    return 0


# ---------------------------------------------------------------------------
# Autumnal diapause induction
# ---------------------------------------------------------------------------
class DiapauseInductionModel:
    """Pluggable statistical model mapping photoperiod -> % diapausant eggs.

    In the original R package this is a fitted ``lm`` object
    (``data(diapause_model)``, a degree-8 polynomial of day length,
    Lacour et al. 2015) stored as an ``.rda`` binary. That fitted model is
    not available in plain-text form, so by default this class uses a
    logistic approximation of the same photoperiodic response (diapause
    induction rises sharply below the critical photoperiod). Replace
    ``predict_fn`` with coefficients extracted from the original R model
    (see ``scripts/export_r_models.R``) for full numerical parity.
    """

    def __init__(self, predict_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None):
        self._predict_fn = predict_fn or self._default_logistic

    @staticmethod
    def _default_logistic(photo: np.ndarray, cpp: float = 13.5, slope: float = 3.0) -> np.ndarray:
        """Placeholder logistic response, calibrated qualitatively (not
        numerically) to Lacour et al. 2015: diapause induction (%) increases
        as photoperiod falls below the critical value ``cpp`` (hours).
        """
        return 100.0 / (1.0 + np.exp(slope * (photo - cpp)))

    def predict(self, photoperiod: np.ndarray) -> np.ndarray:
        return self._predict_fn(np.asarray(photoperiod, dtype=float))

    @classmethod
    def from_polynomial(cls, coefficients: Sequence[float]) -> "DiapauseInductionModel":
        """Build a model from polynomial coefficients (highest degree
        first, as returned by ``numpy.polyfit`` or exported from R's
        ``coef(diapause_model)`` after reordering).
        """
        poly = np.poly1d(coefficients)
        return cls(predict_fn=lambda photo: poly(photo))

    @classmethod
    def from_csv_grid(
        cls, path: str, daylength_col: str = "daylength", falling_col: str = "falling"
    ) -> "DiapauseInductionModel":
        """Build a model from a (daylength -> % falling into diapause)
        prediction grid exported by ``scripts/export_r_models.R``, via 1D
        linear interpolation. Closer to the original degree-8 polynomial
        ``lm`` than the default logistic placeholder, without needing to
        refit anything.
        """
        import pandas as pd

        df = pd.read_csv(path).sort_values(daylength_col)
        x = df[daylength_col].to_numpy(dtype=float)
        y = df[falling_col].to_numpy(dtype=float)

        def _interp(photo: np.ndarray) -> np.ndarray:
            return np.interp(photo, x, y, left=y[0], right=y[-1])

        return cls(predict_fn=_interp)


def diapause_induction(
    dates: Union[DateLike, Sequence[DateLike]],
    lon: float = 7.216,
    lat: float = 43.658,
    model: Optional[DiapauseInductionModel] = None,
) -> np.ndarray:
    """Daily fraction (0-1) of eggs entering autumnal diapause.

    Port of ``R/diapause_induction.r``. Only julian days in [237, 350] can
    have non-zero induction (matching the original hard bounds).

    Parameters
    ----------
    dates : sequence of dates.
    lon, lat : location coordinates (decimal degrees).
    model : a :class:`DiapauseInductionModel`; defaults to a placeholder
        logistic response if not supplied (see class docstring for caveats).
    """
    model = model or DiapauseInductionModel()
    dt_index = pd.to_datetime(np.atleast_1d(np.array(dates, dtype=object)))
    jd = dt_index.dayofyear.to_numpy(dtype=float)
    photo = day_length(dates, lon, lat).daylength

    falling = model.predict(photo)
    falling = np.where(jd > 350, 0.0, falling)
    falling = np.where(jd < 237, 0.0, falling)
    return falling / 100.0


# ---------------------------------------------------------------------------
# Springtime diapause emergence
# ---------------------------------------------------------------------------
@dataclass
class DiapauseEmergenceResult:
    jd: np.ndarray
    photoperiod: np.ndarray
    emergency: np.ndarray


def diapause_emergency(
    dates: Union[DateLike, Sequence[DateLike]],
    lon: float = 7.216,
    lat: float = 43.658,
    cpp_min: float = 11.5,
    jdmax: int = 110,
    bounddays: int = 10,
    varjd: float = 10.0,
    truncated: bool = False,
    precip: Optional[np.ndarray] = None,
    require_rain: bool = False,
    rain_window_days: int = 7,
) -> DiapauseEmergenceResult:
    """Daily probability (0-1) of diapausant-egg springtime hatching.

    Port of ``R/diapause_emergency.r``.

    Parameters
    ----------
    dates : sequence of dates.
    lon, lat : location coordinates.
    cpp_min : critical photoperiod (hours) marking the earliest possible
        emergence day.
    jdmax : julian day of maximal springtime emergence (default 110, ~20
        April).
    bounddays : days of uncertainty for the emergence window bounds.
    varjd : standard deviation (days) of the emergence curve.
    truncated : use a truncated Gaussian (bounded to [jd_ini, jdmax])
        instead of a plain Gaussian re-normalised over the window.
    precip : optional daily precipitation (mm), same length as ``dates``.
        Required if ``require_rain=True``.
    require_rain : if True, gate springtime hatching on rainfall, mirroring
        Tran et al. (2013)'s "hatching also depends on the first
        precipitation event in spring" mechanism (also used by
        ``pyjia2016``'s ``z2``/``P_week`` condition). When enabled, the
        photoperiod-driven emergence curve is *held back* (probability 0)
        within each year's emergence window until the first day with
        rainfall in the trailing ``rain_window_days`` days; from that day
        onward, the remaining (originally later, now front-loaded) part
        of the curve is used, renormalised so the total probability mass
        for that year's window still sums to 1 (hatching is delayed, not
        lost). If no such rain day occurs within a given year's window,
        emergence stays 0 for that entire year (eggs remain dormant --
        a deliberately harsh but documented "no rain, no hatch" outcome).
    rain_window_days : trailing window (days) used to check for recent
        rainfall when ``require_rain=True``. Default 7, matching Jia et
        al. (2016)'s "P_week" convention.
    """
    dt_index = pd.to_datetime(np.atleast_1d(np.array(dates, dtype=object)))
    jd = dt_index.dayofyear.to_numpy(dtype=float)
    photo = day_length(dates, lon, lat).daylength

    jdmax = min(jdmax, int(jd.max()))
    jdmax = max(jdmax, int(jd.min()))

    jd_ini_candidates = jd[photo > cpp_min]
    jd_ini = float(jd_ini_candidates[0]) if len(jd_ini_candidates) else float(jdmax)
    jd_ini = min(jd_ini, jdmax)
    mid_jd = (jd_ini + jdmax) / 2.0

    window = np.arange(jd_ini - bounddays, jdmax + 1)

    if truncated:
        window = np.arange(jd_ini, jdmax + 1)
        a, b = (jd_ini - mid_jd) / varjd, (jdmax - mid_jd) / varjd
        d_dis_day = truncnorm.pdf(window, a, b, loc=mid_jd, scale=varjd)
    else:
        d_dis_day = norm.pdf(window, loc=mid_jd - bounddays / 2.0, scale=varjd)

    scaled = d_dis_day / d_dis_day.sum()

    meanpp_df = pd.DataFrame({"jd": window, "emergency": scaled})
    meanpp_df = meanpp_df.groupby("jd", as_index=False)["emergency"].sum()

    temp = pd.DataFrame({"jd": jd, "photoperiod": photo})
    merged = temp.merge(meanpp_df, on="jd", how="left")
    merged["emergency"] = merged["emergency"].fillna(0.0)

    if require_rain:
        if precip is None:
            raise ValueError("precip is required when require_rain=True")
        merged["date"] = dt_index
        merged["year"] = dt_index.year
        precip = np.asarray(precip, dtype=float)
        rain_recent = (
            pd.Series(precip).rolling(rain_window_days, min_periods=1).sum() > 0
        ).to_numpy()
        merged["rain_recent"] = rain_recent

        gated = merged["emergency"].to_numpy().copy()
        for year, idx in merged.groupby("year").groups.items():
            idx = np.asarray(idx)
            in_window = merged.loc[idx, "emergency"].to_numpy() > 0
            if not in_window.any():
                continue
            window_idx = idx[in_window]
            rain_mask = merged.loc[window_idx, "rain_recent"].to_numpy()
            if not rain_mask.any():
                # no rain ever satisfied the condition this year: hold everything
                gated[window_idx] = 0.0
                continue
            first_rain_pos = int(np.argmax(rain_mask))  # first True
            hold_idx = window_idx[:first_rain_pos]
            keep_idx = window_idx[first_rain_pos:]
            gated[hold_idx] = 0.0
            kept_vals = merged.loc[keep_idx, "emergency"].to_numpy()
            total = kept_vals.sum()
            if total > 0:
                gated[keep_idx] = kept_vals / total * merged.loc[window_idx, "emergency"].sum()
        merged["emergency"] = gated

    return DiapauseEmergenceResult(
        jd=merged["jd"].to_numpy(),
        photoperiod=merged["photoperiod"].to_numpy(),
        emergency=merged["emergency"].to_numpy(),
    )
