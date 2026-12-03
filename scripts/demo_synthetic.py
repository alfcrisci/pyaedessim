"""
Demo end-to-end: dati meteo sintetici -> simulazione di una stagione.

Rispecchia la struttura dell'esempio operativo nel README di rAedesSim
(Castiglione della Pescaia, progetto REDLAV), usando dati sintetici al
posto delle serie ICON-EU/monitoraggio reali e un IdentityWaterModel al
posto del GAM fittato in R (vedi scripts/export_r_models.R per portare
i modelli reali).

Esegui con:  PYTHONPATH=. python3 scripts/demo_synthetic.py
"""

import numpy as np
import pandas as pd

import pyaedessim as pa
from pyaedessim.watermodel import IdentityWaterModel


def build_synthetic_meteo(year: int = 2023, lat: float = 42.76, lon: float = 10.89) -> pa.MeteoData:
    dates = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    doy = dates.dayofyear.to_numpy()
    tmed = 14 + 9 * np.sin(2 * np.pi * (doy - 100) / 365)  # costa toscana
    tmax = tmed + 6
    tmin = tmed - 5
    urel = 68 + 6 * np.cos(2 * np.pi * doy / 365)
    rng = np.random.default_rng(0)
    prec = rng.exponential(1.2, len(dates))
    prec[prec < 1] = 0

    df = pd.DataFrame(
        dict(dates=dates, tmed=tmed, tmax=tmax, tmin=tmin, rhum=urel, prec=prec)
    )
    return pa.MeteoData.from_dataframe(
        df, station_name="Castiglione_della_Pescaia_synth", lat=lat, lon=lon, elevation=5
    )


def main() -> None:
    meteo = build_synthetic_meteo()

    container_tomb = pa.BioContainer(
        nrecipients=1, lat=42.7609, lon=10.8879, elevation=5,
        watermodel=IdentityWaterModel(), site_name="tombino_synth",
    )

    biometeo = pa.BioMeteo.build(
        meteo, container_tomb,
        startday=61,     # 1 marzo
        datemax=140,
        varjd=15,
    )

    ini_population = pa.BioPopulation(eggs=0, larvae=0, pupae=0, adults=0, eggs_diap=400)
    parameters = pa.BioParameters(alfa_l=0.8, alfa_a=1.8, egn=95, l_density=100)

    result = pa.simulate(
        biometeo, ini_population, parameters, container_tomb,
        stochastic=True, n_sampling=10, seed=42, inibition=True, id_sim="demo_synthetic",
    )

    print(result.ts_population.describe())
    result.ts_population.to_csv("/tmp/pyaedessim_demo_population.csv")
    print("\nSalvato: /tmp/pyaedessim_demo_population.csv")


if __name__ == "__main__":
    main()
