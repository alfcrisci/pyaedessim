"""
Calibrazione per grid-search dei parametri di competizione intraspecifica
(``alfa_l``, ``alfa_a``) e opzionalmente di ``egn``/``l_density``, per far
combaciare un output simulato (tipicamente il picco di ovideposizione in
una finestra temporale) con un valore target osservato.

Variante orientata a un singolo target scalare (es. "picco bisettimanale
di 900 uova") della logica di ``R/biofitmodel.r`` (che minimizza l'RMSE
contro un'intera serie di monitoraggio in ``i_monitoring``). Il porting
completo di ``biofitmodel.r``/``check_fit_initial.r`` (fit contro serie
osservate multi-punto) resta da fare -- vedi README.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from .biometeo import BioMeteo
from .container import BioContainer
from .ode_model import simulate
from .population import BioParameters, BioPopulation


@dataclass
class GridSearchResult:
    grid: pd.DataFrame               # tutte le combinazioni provate + metrica
    best_parameters: BioParameters
    best_metric: float
    best_ts_population: pd.DataFrame  # serie completa della combinazione migliore


def _default_metric(simulated_peak: float, target: float) -> float:
    return abs(simulated_peak - target)


def grid_search_peak_target(
    biometeo: BioMeteo,
    container: BioContainer,
    initial_population: BioPopulation,
    target_value: float,
    target_year: int,
    alfa_l_range: Sequence[float],
    alfa_a_range: Sequence[float],
    egn_range: Optional[Sequence[float]] = None,
    l_density_range: Optional[Sequence[float]] = None,
    window: str = "15D",
    output_col: str = "oviposition",
    agg: str = "sum",
    metric_fn: Optional[Callable[[float, float], float]] = None,
    inibition: bool = True,
) -> GridSearchResult:
    """Cerca, su una griglia di parametri, la combinazione che porta il
    picco di ``output_col`` (aggregato su finestre ``window``, es. "15D"
    per bisettimanale, "7D" per settimanale) nell'anno ``target_year`` il
    più vicino possibile a ``target_value``.

    Ogni combinazione lancia una simulazione deterministica completa
    (``stochastic=False``) sull'intero ``biometeo`` fornito -- passa un
    ``biometeo`` già limitato a un periodo di "warm-up" ragionevole (es.
    3-4 anni prima dell'anno target) per tenere i tempi di calcolo bassi.
    """
    metric_fn = metric_fn or _default_metric
    egn_range = egn_range if egn_range is not None else [None]
    l_density_range = l_density_range if l_density_range is not None else [None]

    rows = []
    best = None

    for alfa_l, alfa_a, egn, l_density in product(alfa_l_range, alfa_a_range, egn_range, l_density_range):
        params = BioParameters(
            alfa_l=alfa_l,
            alfa_a=alfa_a,
            egn=egn if egn is not None else BioParameters().egn,
            l_density=l_density if l_density is not None else BioParameters().l_density,
        )
        result = simulate(
            biometeo, initial_population, params, container,
            stochastic=False, inibition=inibition,
        )
        ts = result.ts_population
        ts_year = ts[ts.index.year == target_year]
        if len(ts_year) == 0:
            peak = np.nan
        else:
            aggregated = ts_year[output_col].resample(window).agg(agg)
            peak = float(aggregated.max())

        score = metric_fn(peak, target_value) if not np.isnan(peak) else np.inf

        rows.append(
            {
                "alfa_l": alfa_l,
                "alfa_a": alfa_a,
                "egn": params.egn,
                "l_density": params.l_density,
                "picco_simulato": peak,
                "score": score,
            }
        )

        if best is None or score < best["score"]:
            best = {"score": score, "params": params, "ts": ts}

    grid_df = pd.DataFrame(rows).sort_values("score").reset_index(drop=True)

    return GridSearchResult(
        grid=grid_df,
        best_parameters=best["params"],
        best_metric=best["score"],
        best_ts_population=best["ts"],
    )
