"""
Breeding-site container definition.

Port of ``R/biocontainer.r`` (geometry/evaporation-related fields are kept
but not all are wired into the simulation yet -- see README "Not yet
ported" section).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .watermodel import IdentityWaterModel, WaterTemperatureModel


@dataclass
class BioContainer:
    """A breeding-site habitat (trap, urban manhole, ...).

    Only the subset of the original R fields actually consumed by the
    population/water-temperature pipeline is included by default; extend
    as needed (evaporation geometry, underplate fraction, etc. -- see
    ``R/biocontainer.r`` and ``R/psychro_function.r`` for the full
    evaporation model, not yet ported).
    """

    type: str = "Trap REDLAV ITA"
    nrecipients: int = 1
    capacity: float = 1000.0          # cm^3
    init_vol: float = 750.0           # cm^3
    frac_init_vol: float = 0.75
    min_fraction: float = 0.0         # residual water floor (0-1 of capacity),
    # see pyaedessim.waterbalance.WaterBalance.simulate docstring. Storm
    # drains / manholes ("tombini") retain a permanent trapped-water sump
    # even in dry weather and never fully dry out -- set e.g. 0.10 for
    # those, vs. 0.0 (default) for small open recipients that can.
    surface_area: float = 50.0        # cm^2 (water-air interface)
    lat: float = 43.5
    lon: float = 11.27
    elevation: float = 100.0
    timezone: str = "Europe/Rome"
    watermodel: WaterTemperatureModel = field(default_factory=IdentityWaterModel)
    ID: str = "NA"
    site_name: str = "NA"

    @property
    def pooled_volume_current(self) -> float:
        """Current pooled water volume (ml), used by ``flag_inib``."""
        return self.init_vol * self.frac_init_vol * self.nrecipients

    @property
    def base_area(self) -> float:
        """Total water-air interface area across all recipients (cm^2)."""
        return self.surface_area * self.nrecipients
