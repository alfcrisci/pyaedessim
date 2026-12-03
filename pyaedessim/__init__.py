"""
pyaedessim
==========

Python port of the R package `rAedesSim` (Crisci et al., CNR-IBIMET / ASL2
Lucca, progetto REDLAV) for simulating *Aedes albopictus* mosquito
population dynamics from daily meteorological data.

This is a work-in-progress skeleton. See README.md for porting status.
"""

from .rates import trans_rates, mortality_rate, develop_rate, shoonfield_rate
from .daylength import day_length
from .diapause import diapause_emergency, diapause_induction, flag_inib
from .population import BioParameters, BioPopulation
from .container import BioContainer
from .meteo import MeteoData, DryDayInfo, drydaycons, weigthdry
from .biometeo import BioMeteo
from .ode_model import biomodel_step, simulate
from .fitting import GridSearchResult, grid_search_peak_target
from .waterbalance import WaterBalance

__version__ = "0.1.0"

__all__ = [
    "trans_rates",
    "mortality_rate",
    "develop_rate",
    "shoonfield_rate",
    "day_length",
    "diapause_emergency",
    "diapause_induction",
    "flag_inib",
    "BioParameters",
    "BioPopulation",
    "BioContainer",
    "MeteoData",
    "DryDayInfo",
    "drydaycons",
    "weigthdry",
    "BioMeteo",
    "biomodel_step",
    "simulate",
    "GridSearchResult",
    "grid_search_peak_target",
    "WaterBalance",
]
