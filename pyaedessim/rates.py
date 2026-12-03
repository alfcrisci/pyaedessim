"""
Daily transition, mortality and developmental rate functions for
*Aedes albopictus*.

Direct port of ``R/trans_rates.r``, ``R/mortality_rate.r`` and
``R/develop_rate.r`` from the original rAedesSim R package.

References
----------
Poletti P. et al. (2011) Transmission Potential of Chikungunya Virus and
Control Measures: The Case of Italy. PLoS ONE 6(5): e18860.

Magori K. et al. (2009) Skeeter Buster: A Stochastic, Spatially Explicit
Modeling Tool for Studying Aedes aegypti Population Replacement and
Population Suppression Strategies. PLoS Negl Trop Dis 3(9): e508.

Otero M., Solari H., Schweigmann N. (2006) A stochastic population dynamic
model for aedes aegypti. Bull. Math. Biol. 68, 1945-1974.

Brady O.J. et al. (2013) Modelling adult Aedes aegypti and Aedes albopictus
survival at different temperatures. Parasites & Vectors 6:351.
"""

from __future__ import annotations

import math
from typing import Literal

Transition = Literal["Ovideposition", "Eggs2larvae", "Larvae2Pupae", "Pupae2Adult"]
Stage = Literal["Eggs", "Larval", "Pupae", "Adult", "Diapausant Eggs"]


def trans_rates(
    tair: float = 24.0,
    twater: float = 24.0,
    transition: Transition = "Ovideposition",
    flag_i: bool = False,
    inib: float = 0.63,
) -> float:
    """Daily transition rate (day^-1) between Aedes life stages.

    Parameters
    ----------
    tair : mean air temperature (Celsius). Used only for "Ovideposition".
    twater : mean water temperature (Celsius). Used for all other transitions.
    transition : one of "Ovideposition", "Eggs2larvae", "Larvae2Pupae",
        "Pupae2Adult".
    flag_i : if True, apply larval-stage hatching inhibition (``inib``) to
        the "Larvae2Pupae" transition (port of ``flag_I`` in the R code).
    inib : inhibition fraction (0-1) applied when ``flag_i`` is True.

    Returns
    -------
    float
        Daily rate (day^-1).
    """
    if transition == "Ovideposition":
        return 1.0 / ((0.046 * tair**2) - (2.770 * tair) + 45.300)

    if transition == "Eggs2larvae":
        return 1.0 / ((0.120 * twater**2) - (6.600 * twater) + 98.000)

    if transition == "Larvae2Pupae":
        rate = 1.0 / (
            6.900 - (4.000 * math.exp(-(((twater - 20) / 4.100) ** 2)))
        )
        if flag_i:
            rate = rate * (1 - inib)
        return rate

    if transition == "Pupae2Adult":
        return 1.0 / ((0.027 * twater**2) - (1.700 * twater) + 27.700)

    raise ValueError(f"Unknown transition: {transition!r}")


def mortality_rate(
    tair: float = 24.0,
    twater: float = 24.0,
    urel: float = 60.0,
    stage: Stage = "Eggs",
    air_dryness: bool = False,
    tmin: float | None = None,
) -> float:
    """Daily mortality rate for a given Aedes life stage.

    Parameters
    ----------
    tair : mean air temperature (Celsius).
    twater : mean water temperature (Celsius).
    urel : mean relative humidity (0-100 %).
    stage : one of "Eggs", "Larval", "Pupae", "Adult", "Diapausant Eggs".
    air_dryness : if True and stage == "Adult", add a saturation-deficit
        penalty term to adult mortality.
    tmin : minimum (winter) air temperature, required only for
        stage == "Diapausant Eggs".

    Returns
    -------
    float
        Daily mortality rate.

    Notes
    -----
    The original R function used a global ``sd`` (saturation deficit)
    variable for the ``air_dryness`` branch that was never defined in the
    package; here the locally computed ``sature_deficit`` is used instead,
    which is the evident intent of the original author.
    """
    sature_deficit = 6.1078 * 10 ** ((7.5 * tair) / (237.7 + tair)) * (1 - urel / 100)
    sature_deficit = min(sature_deficit, 30.0)

    if stage == "Eggs":
        if twater < 35.0 or twater > 15.0:
            me = 506 - (506 * math.exp(-(((twater - 25) / 27.3) ** 6)))
        else:
            me = 1.220816
        return max(me, 0.05)

    if stage == "Larval":
        return 0.029 + (858 * math.exp(twater - 43.4))

    if stage == "Pupae":
        return 0.021 + (37.000 * math.exp(twater - 36.800))

    if stage == "Adult":
        base = 0.031 + (95820 * math.exp(tair - 50.400))
        if air_dryness:
            base = base + 0.04 * (sature_deficit - 10) / (30 - 10)
        return base

    if stage == "Diapausant Eggs":
        if tmin is None:
            raise ValueError("tmin is required for stage='Diapausant Eggs'")
        tmin_r = round(tmin)
        if tmin_r > 2:
            return 0.0
        if -10 < tmin_r <= 2:
            return -1.2346 * tmin_r + 8.179
        if -14 < tmin_r <= -10:
            return -18.75 * tmin_r - 166.67
        return 100.0

    raise ValueError(f"Unknown stage: {stage!r}")


def develop_rate(
    temp: float,
    dr25: float,
    ea: float,
    ei: float,
    ti: float,
    t25: float = 298.0,
    gas_constant: float = 1.987,
) -> float:
    """Schoonfield/Sharpe-DeMichele developmental rate as a function of
    temperature (port of ``R/develop_rate.r``).

    Parameters
    ----------
    temp : temperature in Celsius (converted internally to a Kelvin-like
        scale exactly as in the original R code: ``temp + 273.5``).
    dr25 : developmental rate at the reference temperature (25 C).
    ea : enthalpy of activation.
    ei : enthalpy of inactivation.
    ti : temperature of inactivation (same absolute scale as ``t25``).
    t25 : reference temperature, default 298 (approx. 25 C on the
        ``+273.5`` scale used by the original code).
    gas_constant : universal gas constant. The original R package
        referenced an undefined global ``R``; the conventional value for
        Schoonfield-type models with EA/EI in cal/mol (1.987 cal/(mol K))
        is used here by default. Pass ``gas_constant=8.314`` if your
        enthalpy parameters (from ``shoonfield_table``) are in J/mol.

    Returns
    -------
    float
        Developmental rate (1/day), consistent with the units of ``dr25``.
    """
    t = temp + 273.5
    numerator = dr25 * (t / t25) * math.exp((ea / gas_constant) * (1 / t25 - 1 / t))
    denominator = 1 + math.exp((ei / gas_constant) * (1 / ti - 1 / t))
    return numerator / denominator


def shoonfield_rate(*args, **kwargs) -> float:
    """Alias of :func:`develop_rate`.

    In the original R package ``shoonfield.r`` only documents the
    ``shoonfield_table`` dataset (Schoonfield/Sharpe-DeMichele parameters
    per life stage); the actual rate formula lives in ``develop_rate.r``.
    This alias is kept for naming parity with the R package's vocabulary.
    """
    return develop_rate(*args, **kwargs)
