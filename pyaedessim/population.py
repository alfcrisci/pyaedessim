"""
Population state and biological parameter containers.

Port of ``R/biopopulation.r`` and ``R/bioparameters.r``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class BioParameters:
    """Species-level biological parameters (port of ``bioparameters``)."""

    alfa_l: float = 1.0          # larval intraspecific competition coefficient
    alfa_a: float = 0.0          # adult intraspecific competition coefficient
    exp_lar: float = 1.0         # Gompertz exponent for competition modulation
    l_density: float = 100.0     # critical larval density (N / L)
    sex_ratio: float = 0.5
    egn: float = 16.0            # mean eggs per gonotrophic cycle
    ef: float = 0.83             # pupal emergence factor
    inib: float = 0.0            # larval hatching inhibition factor
    sspp: str = "Albopictus"
    genus_sspp: str = "Aedes"
    order_sspp: str = "Diptera"
    geo_area: str = "Tuscany"
    name_location: str | None = None


@dataclass
class BioPopulation:
    """Daily population state (port of ``biopopulation``).

    Attributes
    ----------
    eggs : non-diapausant egg count.
    larvae : larvae count.
    pupae : pupae count.
    adults : adult female count.
    eggs_diap : diapausant egg count.
    """

    eggs: float = 10000.0
    larvae: float = 0.0
    pupae: float = 0.0
    adults: float = 0.0
    eggs_diap: float = 10.0
    ID: str = "NA"

    def copy(self) -> "BioPopulation":
        return BioPopulation(
            eggs=self.eggs,
            larvae=self.larvae,
            pupae=self.pupae,
            adults=self.adults,
            eggs_diap=self.eggs_diap,
            ID=self.ID,
        )
