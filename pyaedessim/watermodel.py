"""
Water temperature model.

In the original R package, each ``biocontainer`` (trap, manhole, ...) holds
a *fitted* statistical model (an ``mgcv::gam`` or ``lm`` object, e.g.
``trap_tosc_wmodel.rda`` / ``tombino_tosc_wmodel.rda``) used to predict
daily mean water temperature from ``daylength``, ``tmed`` and ``tmin``:

    tmedwater ~ daylength + tmed ( + tmax + tmin )

Those fitted R objects are binary (.rda) and cannot be parsed without R, so
this module defines a small, swappable interface plus two concrete
implementations:

- :class:`LinearWaterModel` - fit directly in Python from paired
  (daylength, tmed[, tmin]) -> tmedwater observations, e.g. exported from
  the same monitoring data used to fit the original R GAMs. This is the
  recommended path once you have the training data.
- :class:`CoefficientWaterModel` - reconstruct predictions from
  coefficients / a prediction grid exported from R (see
  ``scripts/export_r_models.R``), without needing to refit anything.

Both expose the same ``predict(daylength, tmed, tmin=None) -> np.ndarray``
signature used by :mod:`pyaedessim.biometeo`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np
import pandas as pd


class WaterTemperatureModel(Protocol):
    def predict(
        self,
        daylength: np.ndarray,
        tmed: np.ndarray,
        tmin: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        ...


@dataclass
class LinearWaterModel:
    """OLS fit of ``tmedwater ~ daylength + tmed (+ tmin)``.

    A pragmatic, dependency-light stand-in for the original ``mgcv::gam``
    water models. Swap in :class:`CoefficientWaterModel` or a
    ``pygam.LinearGAM`` wrapper if closer numerical fidelity to the
    original smooth terms is required.
    """

    intercept: float
    coef_daylength: float
    coef_tmed: float
    coef_tmin: float = 0.0

    @classmethod
    def fit(
        cls,
        daylength: np.ndarray,
        tmed: np.ndarray,
        tmedwater: np.ndarray,
        tmin: Optional[np.ndarray] = None,
    ) -> "LinearWaterModel":
        cols = {"daylength": daylength, "tmed": tmed}
        if tmin is not None:
            cols["tmin"] = tmin
        x = pd.DataFrame(cols)
        x.insert(0, "intercept", 1.0)
        y = np.asarray(tmedwater, dtype=float)

        beta, *_ = np.linalg.lstsq(x.to_numpy(dtype=float), y, rcond=None)
        beta_map = dict(zip(x.columns, beta))
        return cls(
            intercept=beta_map["intercept"],
            coef_daylength=beta_map["daylength"],
            coef_tmed=beta_map["tmed"],
            coef_tmin=beta_map.get("tmin", 0.0),
        )

    def predict(
        self,
        daylength: np.ndarray,
        tmed: np.ndarray,
        tmin: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        daylength = np.asarray(daylength, dtype=float)
        tmed = np.asarray(tmed, dtype=float)
        pred = self.intercept + self.coef_daylength * daylength + self.coef_tmed * tmed
        if tmin is not None and self.coef_tmin:
            pred = pred + self.coef_tmin * np.asarray(tmin, dtype=float)
        return pred


@dataclass
class CoefficientWaterModel:
    """Water model built from a raw prediction grid exported from the
    original R ``mgcv::gam`` object (see ``scripts/export_r_models.R``),
    interpolated with :class:`scipy.interpolate.RBFInterpolator` or a
    simple nearest/linear grid interpolation over (daylength, tmed).

    This offers closer numerical parity to the original GAM than
    :class:`LinearWaterModel` without needing to refit in Python.
    """

    grid_daylength: np.ndarray
    grid_tmed: np.ndarray
    grid_tmedwater: np.ndarray

    @classmethod
    def from_csv(
        cls,
        path: str,
        daylength_col: str = "daylength",
        tmed_col: str = "tmed",
        tmedwater_col: str = "tmedwater",
    ) -> "CoefficientWaterModel":
        """Load a prediction grid exported by ``scripts/export_r_models.R``
        (``daylength, tmed, tmin, tmedwater`` columns; ``tmin`` is ignored
        here -- the 2D interpolator only uses daylength/tmed, matching the
        two variables both original water models share).
        """
        df = pd.read_csv(path)
        return cls(
            grid_daylength=df[daylength_col].to_numpy(dtype=float),
            grid_tmed=df[tmed_col].to_numpy(dtype=float),
            grid_tmedwater=df[tmedwater_col].to_numpy(dtype=float),
        )

    def predict(
        self,
        daylength: np.ndarray,
        tmed: np.ndarray,
        tmin: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        from scipy.interpolate import griddata

        points = np.column_stack([self.grid_daylength, self.grid_tmed])
        query = np.column_stack([np.asarray(daylength, dtype=float), np.asarray(tmed, dtype=float)])
        pred = griddata(points, self.grid_tmedwater, query, method="linear")
        # fall back to nearest for out-of-hull query points
        nan_mask = np.isnan(pred)
        if nan_mask.any():
            pred[nan_mask] = griddata(points, self.grid_tmedwater, query[nan_mask], method="nearest")
        return pred


class IdentityWaterModel:
    """Fallback model: water temperature == air temperature.

    Useful as a quick default before a real fitted water model is
    available; matches the R code's own NA fallback behaviour
    (``w_tmed[is.na] <- tmed[is.na]``).
    """

    def predict(
        self,
        daylength: np.ndarray,
        tmed: np.ndarray,
        tmin: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return np.asarray(tmed, dtype=float)


@dataclass
class DampedShadeWaterModel:
    """Pragmatic stand-in for a shaded small-volume container, pending the
    real fitted GAM water model (see ``scripts/export_r_models.R``).

    Water temperature in a small, shaded recipient tends to track air
    temperature closely but with two effects a plain
    :class:`IdentityWaterModel` ignores:

    1. **Thermal inertia**: water lags and smooths daily air-temperature
       swings rather than following them instantaneously. Modelled here as
       an exponentially-weighted moving average of ``tmed`` with a time
       constant ``inertia_days`` -- shorter for small volumes (little
       thermal mass), longer for large ones.
    2. **Absence of direct solar gain**: a shaded container has no direct
       radiative heating, so it runs slightly cooler on average than an
       equivalent sun-exposed container (which the original R GAMs were
       fitted on, typically trap/manhole sites at least partly exposed).
       Modelled as a small constant negative offset, ``shade_offset``.

    Both parameters are rough, physically-motivated defaults, not fitted
    values -- treat this as a placeholder until the real GAM (or a refit
    on shaded-container monitoring data) is available.
    """

    inertia_days: float = 3.0
    shade_offset: float = -0.5

    def predict(
        self,
        daylength: np.ndarray,
        tmed: np.ndarray,
        tmin: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        tmed_s = pd.Series(np.asarray(tmed, dtype=float))
        smoothed = tmed_s.ewm(span=self.inertia_days, adjust=False).mean()
        return (smoothed + self.shade_offset).to_numpy()
