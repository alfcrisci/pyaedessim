"""
Core population model.

Port of ``src/odeparms.c`` (the ``derivs``/``initmod`` C functions called by
``deSolve::ode(method="ode45")``) and of the daily simulation loop in
``R/biomodel.r``.

Numerical note on the ODE system
---------------------------------
The original C ``derivs`` function is *not* a classical kinetic ODE: at
each evaluation it recomputes L1..L8 as a sequential (Gauss-Seidel style)
chain of algebraic expressions from the *current* state ``y`` and the
day's fixed parameters, then returns ``dL_i/dt = L_i`` (i.e. the freshly
computed values themselves, not their time-derivative in a physical
sense). Integrating this over ``time_interval`` "hours" starting from
``y0 = 0`` is the original author's device for turning per-day
instantaneous rates into cumulative daily transition totals. This module
reproduces that exact recursive formula (see :func:`_derivs`) rather than
reinterpreting it, to preserve numerical parity with rAedesSim.

``deSolve``'s ``rkMethod("ode45")`` (Dormand-Prince) is approximated here
with :func:`scipy.integrate.solve_ivp`'s ``RK45`` integrator, which is
algorithmically the same family but not bit-identical; expect small
floating point differences, not qualitative ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from .biometeo import BioMeteo
from .container import BioContainer
from .diapause import flag_inib
from .population import BioParameters, BioPopulation
from .rates import mortality_rate, trans_rates
from .waterbalance import WaterBalance


@dataclass
class ODEParams:
    f_ovo_a: float
    f_trans_u2l: float
    f_trans_l2p: float
    f_trans_p2a: float
    ma: float
    mu: float
    mp: float
    ml: float
    alfa_l: float
    alfa_a: float
    ef: float
    egn: float
    N_ini_a: float
    N_ini_p: float
    N_ini_l: float
    N_ini_u: float
    sexratio: float
    deltatime: float


def _derivs(_t: float, y: np.ndarray, p: ODEParams) -> np.ndarray:
    """Port of ``derivs()`` in ``src/odeparms.c``. See module docstring for
    the non-standard "algebraic ODE" semantics reproduced here.
    """
    y0 = y  # original (unmodified) state at this call, matches C's pre-mutation reads

    l1 = p.f_ovo_a * p.sexratio * (p.N_ini_a + y0[6] - y0[7]) / p.deltatime
    l2 = p.mu * (p.N_ini_u + p.egn * l1) + y0[2] / p.deltatime
    l3 = p.f_trans_u2l * (p.N_ini_u + p.egn * l1 - l2) / p.deltatime
    l4 = p.f_trans_l2p * (p.N_ini_l + l3 - y0[4]) / p.deltatime
    l5 = (p.ml * (p.N_ini_l + l3 - l4) + p.alfa_l * (l3 - l4) ** 2) / p.deltatime
    l6 = p.mp * (p.N_ini_p + l4 - y0[6]) / p.deltatime
    l7 = p.f_trans_p2a * (p.N_ini_p + l4 - l6) / p.deltatime
    l8 = (
        p.ma * (p.N_ini_a + l7 - y0[7])
        + p.alfa_a * (p.sexratio * (p.N_ini_a + l7 - y0[7])) ** 2
    ) / p.deltatime

    return np.array([l1, l2, l3, l4, l5, l6, l7, l8])


def _integrate_day(params: ODEParams, time_interval: int = 24) -> np.ndarray:
    """Integrate the daily algebraic-ODE system over ``time_interval``
    "hours" starting from the zero state, returning L1..L8 at the last step
    (mirrors ``ode(...)[nrow(...), 2:9]`` in ``biomodel.r``).

    Tight tolerances (``rtol=1e-8``, ``atol=1e-10``) are used deliberately:
    this system's "derivative" is the algebraic output itself (see module
    docstring), so it behaves like a fixed-point relaxation rather than a
    physical ODE and is more prone to numerical blow-up than a typical
    kinetic system under loose adaptive-step tolerances, especially at
    very low population values (near-zero denominators feeding back
    through the L3..L7 chain). ``deSolve``'s ``ode45`` in R defaults to
    ``rtol=1e-6``; tightening further here is a deliberate safety margin,
    not an attempt to match R's defaults exactly.
    """
    y0 = np.zeros(8)
    t_span = (0, time_interval - 1)
    sol = solve_ivp(
        _derivs,
        t_span,
        y0,
        args=(params,),
        method="RK45",
        t_eval=[time_interval - 1],
        rtol=1e-8,
        atol=1e-10,
        max_step=1.0,
    )
    if not sol.success or sol.y.shape[1] == 0:
        # Fixed-point relaxation failed to stay bounded (can happen at very
        # low population states). Fall back to a direct fixed-point solve
        # of the same algebraic chain instead of propagating a crash.
        return _derivs(0.0, np.zeros(8), params)
    return sol.y[:, -1]


def _stochastic_resample(values: np.ndarray, n_sampling: int, rng: np.random.Generator) -> np.ndarray:
    """Port of the stochastic Poisson-resampling block in ``biomodel.r``:
    indices L2..L7 (0-indexed 1..6) are replaced by the rounded mean of
    ``n_sampling`` Poisson draws (mean = the deterministic value), floored
    at 0. L1 and L8 are left untouched, matching the original R loop
    bounds ``for (j in 2:(length(aedesmodelday)-1))``.
    """
    out = values.copy()
    for i in range(1, 7):  # L2..L7
        v = out[i]
        out[i] = 0.0 if v <= 0 else round(float(rng.poisson(max(v, 0.0), size=n_sampling).mean()))
    return out


@dataclass
class DayOutput:
    eggs: float
    diapausant_eggs: float
    larvae: float
    pupae: float
    adult: float
    full_eggs: float
    oviposition: float  # gross new eggs laid this day (par_egn*L1), per container


@dataclass
class ParamOutput:
    f_ovo_a: float
    f_trans_u2l: float
    f_trans_l2p: float
    f_trans_p2a: float
    ma: float
    mu: float
    mp: float
    ml: float
    d_emergency: float
    d_induction: float
    inib_state: int


def biomodel_step(
    biometeo: BioMeteo,
    i_day: int,
    population: BioPopulation,
    parameters: BioParameters,
    container: BioContainer,
    time_interval: int = 24,
    stochastic: bool = True,
    n_sampling: int = 10,
    inibition: bool = False,
    rng: Optional[np.random.Generator] = None,
    water_volume_today: Optional[float] = None,
    dry_threshold_ml: Optional[float] = None,
) -> tuple[DayOutput, ParamOutput]:
    """Advance ``population`` by one day (index ``i_day``, 0-indexed into
    ``biometeo`` arrays) and return the daily outputs. Mutates
    ``population`` in place, exactly like the R version mutates
    ``i_biopopulation`` across loop iterations.

    Port of one iteration of the main loop in ``R/biomodel.r``.

    Parameters
    ----------
    water_volume_today : if provided (e.g. from
        :class:`pyaedessim.waterbalance.WaterBalance`), overrides
        ``container``'s static assumed-full volume for both the larval
        density-inhibition check and the egg-hatching gate below. If
        None (default), behaviour is unchanged from the static-volume
        original: ``container.pooled_volume_current`` is used and
        hatching is never gated by dryness.
    dry_threshold_ml : below this water volume (mL), the container is
        considered too dry for non-diapause eggs to hatch: the
        Eggs->Larvae transition rate is forced to 0 that day (eggs
        accumulate on the dry walls and hatch in a pulse once the
        container refills past this threshold -- see
        :mod:`pyaedessim.waterbalance`). Only takes effect when
        ``water_volume_today`` is provided.

        If None (default), derived automatically as
        ``container.min_fraction * container.capacity`` -- i.e. the
        block/restart threshold tracks the container's own configured
        residual-water floor. For a small open recipient
        (``min_fraction=0``, the default), this means the classic
        "dries to zero, blocks hatching, restarts on the next rain"
        behaviour. For a storm drain / manhole ("tombino") with e.g.
        ``min_fraction=0.10``, evaporation pulls the volume down to (and
        holds it at) that 10% floor during dry spells -- hatching is
        then blocked while sitting exactly at the floor, and any rain
        that pushes the volume even slightly above it immediately
        restarts hatching, layering a rain-triggered pulse on top of the
        density-inhibition brake that's otherwise the dominant mechanism
        for tombini. Pass an explicit value to decouple the two.
    """
    rng = rng or np.random.default_rng()

    if dry_threshold_ml is None:
        dry_threshold_ml = container.min_fraction * container.capacity

    tmed = float(biometeo.tmed_est[i_day])
    twater = float(biometeo.twater_est[i_day])
    urel = biometeo.rhum[i_day]
    urel = 60.0 if (urel is None or np.isnan(urel)) else float(urel)

    alfa_lar = parameters.alfa_l
    alfa_ad = parameters.alfa_a
    par_egn = parameters.egn
    par_ef = parameters.ef

    vol_water = (
        water_volume_today if water_volume_today is not None
        else container.pooled_volume_current
    )

    inib_state = flag_inib(
        n_larvae=population.larvae,
        vol_water=vol_water,
        critical_density=parameters.l_density,
    )
    inib_state = 0 if not inibition else inib_state

    f_ovo_a = trans_rates(tmed, twater, transition="Ovideposition")
    f_trans_u2l = trans_rates(tmed, twater, transition="Eggs2larvae")
    if water_volume_today is not None and water_volume_today <= dry_threshold_ml:
        # Container at or below its floor (0 for an open recipient that
        # can fully dry out; container.min_fraction*capacity for a
        # tombino sitting at its residual sump level): non-diapause eggs
        # sit above the waterline and do not hatch until rain pushes the
        # volume back above this threshold.
        f_trans_u2l = 0.0
    f_trans_l2p = trans_rates(tmed, twater, transition="Larvae2Pupae")
    f_trans_p2a = trans_rates(tmed, twater, transition="Pupae2Adult")

    ma = mortality_rate(tmed, twater, urel, stage="Adult")
    mu = mortality_rate(tmed, twater, urel, stage="Eggs")
    mp = mortality_rate(tmed, twater, urel, stage="Pupae")
    ml = mortality_rate(tmed, twater, urel, stage="Larval")

    params = ODEParams(
        f_ovo_a=f_ovo_a,
        f_trans_u2l=f_trans_u2l,
        f_trans_l2p=f_trans_l2p,
        f_trans_p2a=f_trans_p2a,
        ma=ma,
        mu=mu,
        mp=mp,
        ml=ml,
        alfa_l=alfa_lar,
        alfa_a=alfa_ad,
        ef=par_ef,
        egn=par_egn,
        N_ini_a=population.adults,
        N_ini_p=population.pupae,
        N_ini_l=population.larvae,
        N_ini_u=population.eggs,
        sexratio=parameters.sex_ratio,
        deltatime=time_interval,
    )

    day_result = _integrate_day(params, time_interval)
    if stochastic:
        day_result = _stochastic_resample(day_result, n_sampling, rng)
    else:
        # L1..L8 are population counts and cannot be physically negative.
        # In the original R model this non-negativity is enforced
        # implicitly by the (always-on-by-default) Poisson resampling step,
        # which floors any non-positive draw to 0 -- see
        # _stochastic_resample. Running fully deterministic bypasses that
        # floor, and this self-referential "algebraic ODE" system (see
        # module docstring) can otherwise develop a runaway feedback loop
        # when population counts hover near zero for extended periods
        # (e.g. winter, or a small/unfavourable container): a transiently
        # negative larvae value can leak into the egg count via the
        # day>274 reset rule below and compound across days. Clipping here
        # reproduces the same non-negativity constraint deterministically.
        day_result = np.clip(day_result, 0.0, None)

    l1, l2, l3, l4, l5, l6, l7, l8 = day_result

    if inib_state == 1:
        par_egn = 0.0

    dadults = l7 - l8
    dlarvae = l3 - l5 - l4
    dpupae = l4 - l6 - l7
    deggs_pop = (par_egn * l1 - l2) + population.eggs_diap * biometeo.d_emergency[i_day]
    neggs_diap_pop = (
        population.adults
        * parameters.sex_ratio
        * par_egn
        * f_ovo_a
        * biometeo.d_induction[i_day]
    )

    population.larvae = population.larvae + dlarvae
    population.pupae = population.pupae + dpupae
    population.adults = population.adults + dadults
    population.eggs = population.eggs + deggs_pop

    d_emerg_today = biometeo.d_emergency[i_day]
    if d_emerg_today > 0:
        population.eggs_diap = population.eggs_diap * (1 - d_emerg_today)
    else:
        population.eggs_diap = population.eggs_diap + neggs_diap_pop

    jd_today = int(pd.Timestamp(biometeo.dates[i_day]).dayofyear)
    if jd_today == biometeo.datemax:
        population.eggs_diap = 0.0

    population.eggs_diap = max(population.eggs_diap, 0.0)
    population.eggs = 0.1 if population.eggs < 0 else population.eggs
    if population.eggs < 2 and jd_today > 274:
        population.eggs = population.larvae * 1.15

    population.larvae = max(population.larvae, 0.0)
    population.pupae = max(population.pupae, 0.0)
    population.adults = max(population.adults, 0.0)

    day_out = DayOutput(
        eggs=population.eggs / container.nrecipients,
        diapausant_eggs=population.eggs_diap / container.nrecipients,
        larvae=population.larvae / container.nrecipients,
        pupae=population.pupae / container.nrecipients,
        adult=population.adults / container.nrecipients,
        full_eggs=(population.eggs / container.nrecipients) + neggs_diap_pop / container.nrecipients,
        oviposition=(par_egn * l1) / container.nrecipients,
    )
    param_out = ParamOutput(
        f_ovo_a=f_ovo_a,
        f_trans_u2l=f_trans_u2l,
        f_trans_l2p=f_trans_l2p,
        f_trans_p2a=f_trans_p2a,
        ma=ma,
        mu=mu,
        mp=mp,
        ml=ml,
        d_emergency=biometeo.d_emergency[i_day],
        d_induction=biometeo.d_induction[i_day],
        inib_state=inib_state,
    )
    return day_out, param_out


@dataclass
class SimulationResult:
    ts_population: pd.DataFrame
    ts_parameter: pd.DataFrame
    ID_sim: str = ""
    site_name: str = "NA"
    lat: float = np.nan
    lon: float = np.nan


def simulate(
    biometeo: BioMeteo,
    population: BioPopulation,
    parameters: BioParameters,
    container: BioContainer,
    time_interval: int = 24,
    stochastic: bool = True,
    n_sampling: int = 10,
    inibition: bool = False,
    id_sim: str = "",
    save_parameters: bool = True,
    seed: Optional[int] = None,
    water_balance: Optional["WaterBalance"] = None,
    dry_threshold_ml: Optional[float] = None,
) -> SimulationResult:
    """Run the full daily simulation over ``biometeo``'s date range.

    Port of ``R/biomodel.r``'s outer loop. ``population`` is consumed
    (copied first, not mutated) so the caller's original state is
    preserved across repeated calls (e.g. grid-search fitting).

    Parameters
    ----------
    water_balance : optional :class:`pyaedessim.waterbalance.WaterBalance`
        (same date range as ``biometeo``). If provided, the container's
        actual daily water volume drives both larval-density inhibition
        and an egg-hatching dry-container gate -- see
        :func:`biomodel_step`. If None (default), the container is
        treated as permanently at its static assumed fill level, exactly
        as before this feature was added.
    dry_threshold_ml : passed through to :func:`biomodel_step`. If None
        (default), derived per-call from ``container.min_fraction``.
    """
    pop = population.copy()
    rng = np.random.default_rng(seed)
    ndays = biometeo.ndays

    pop_rows = [
        {
            "index_day": 1,
            "eggs": pop.eggs,
            "diapausant_eggs": pop.eggs_diap,
            "larvae": pop.larvae,
            "pupae": pop.pupae,
            "adult": pop.adults,
            "full_eggs": pop.eggs + pop.eggs_diap,
            "oviposition": 0.0,
            "water_volume_ml": (
                water_balance.volume[0] if water_balance is not None else np.nan
            ),
        }
    ]
    param_rows: list[dict] = []

    for i_day in range(1, ndays):  # 0-indexed; day 1 (index 0) is the initial condition
        water_today = water_balance.volume[i_day] if water_balance is not None else None
        day_out, param_out = biomodel_step(
            biometeo=biometeo,
            i_day=i_day,
            population=pop,
            parameters=parameters,
            container=container,
            time_interval=time_interval,
            stochastic=stochastic,
            n_sampling=n_sampling,
            inibition=inibition,
            water_volume_today=water_today,
            dry_threshold_ml=dry_threshold_ml,
            rng=rng,
        )
        pop_rows.append(
            {
                "index_day": i_day + 1,
                "eggs": day_out.eggs,
                "diapausant_eggs": day_out.diapausant_eggs,
                "larvae": day_out.larvae,
                "pupae": day_out.pupae,
                "adult": day_out.adult,
                "full_eggs": day_out.full_eggs,
                "oviposition": day_out.oviposition,
                "water_volume_ml": water_today if water_today is not None else np.nan,
            }
        )
        if save_parameters:
            param_rows.append(
                {
                    "index_day": i_day + 1,
                    "f_ovo_a": param_out.f_ovo_a,
                    "f_trans_u2l": param_out.f_trans_u2l,
                    "f_trans_l2p": param_out.f_trans_l2p,
                    "f_trans_p2a": param_out.f_trans_p2a,
                    "ma": param_out.ma,
                    "mu": param_out.mu,
                    "mp": param_out.mp,
                    "ml": param_out.ml,
                    "d_emergency": param_out.d_emergency,
                    "d_induction": param_out.d_induction,
                    "inib_state": param_out.inib_state,
                }
            )

    ts_population = pd.DataFrame(pop_rows)
    ts_population.index = biometeo.dates
    ts_parameter = pd.DataFrame(param_rows)
    if len(ts_parameter):
        ts_parameter.index = biometeo.dates[1:]

    return SimulationResult(
        ts_population=ts_population,
        ts_parameter=ts_parameter,
        ID_sim=id_sim,
        site_name=container.site_name,
        lat=container.lat,
        lon=container.lon,
    )
