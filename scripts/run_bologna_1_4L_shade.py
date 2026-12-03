"""
Simulazione deterministica pyaedessim: contenitore da 1.4 L in ombra,
Bologna, serie storica di temperatura 2001-2026.

Modello acqua: DampedShadeWaterModel (media mobile esponenziale + offset
negativo), in attesa del GAM R esportato (vedi scripts/export_r_models.R).
"""

import numpy as np
import pandas as pd

import pyaedessim as pa
from pyaedessim.watermodel import DampedShadeWaterModel

INPUT_XLSX = "/mnt/user-data/uploads/temperature_bologna.xlsx"
OUT_CSV = "/mnt/user-data/outputs/bologna_1.4L_ombra_simulazione.csv"

LAT, LON, ELEV = 44.4949, 11.3426, 54  # Bologna


def main() -> None:
    df = pd.read_excel(INPUT_XLSX)
    df = df.rename(
        columns={
            "Data": "dates",
            "Temperatura media": "tmed",
            "Temperatura massima": "tmax",
            "Temperatura minima": "tmin",
        }
    )
    df["rhum"] = np.nan  # non disponibile: fallback automatico a 60% (non usato di default)
    df["prec"] = np.nan  # non disponibile: non usato dal core della dinamica

    meteo = pa.MeteoData.from_dataframe(
        df, station_name="Bologna", lat=LAT, lon=LON, elevation=ELEV
    )
    print(f"Meteo caricato: {meteo.ndays} giorni, {meteo.dates.min().date()} -> {meteo.dates.max().date()}")

    container = pa.BioContainer(
        nrecipients=1,
        capacity=1400,       # ml, 1.4 L
        init_vol=1400,
        frac_init_vol=1.0,   # assunzione: contenitore sempre pieno
        lat=LAT, lon=LON, elevation=ELEV,
        watermodel=DampedShadeWaterModel(inertia_days=3, shade_offset=-0.5),
        site_name="Bologna_1.4L_ombra",
    )

    biometeo = pa.BioMeteo.build(
        meteo, container,
        startday=1,     # dal 1 gennaio 2001
        datemax=110,    # risveglio primaverile atteso ~20 aprile (Nord Italia)
        varjd=15,
    )

    population = pa.BioPopulation(eggs=100, larvae=0, pupae=0, adults=0, eggs_diap=100)
    # Parametri biologici NON calibrati su questo sito: valori illustrativi
    # (biofitmodel.r / check_fit_initial.r non ancora portati - vedi README).
    parameters = pa.BioParameters(alfa_l=0.8, alfa_a=1.8, egn=95, l_density=100)

    result = pa.simulate(
        biometeo, population, parameters, container,
        stochastic=False,   # richiesto: deterministico
        inibition=True,      # attiva l'inibizione da densità larvale -> il volume del contenitore conta
        id_sim="bologna_1.4L_ombra_2001_2026",
    )

    result.ts_population.to_csv(OUT_CSV)
    print(f"Salvato: {OUT_CSV}")
    print(result.ts_population.describe())

    # riepilogo per anno (picco adulti, giorno del picco)
    yearly = result.ts_population.copy()
    yearly["year"] = yearly.index.year
    peak_per_year = yearly.groupby("year")["adult"].agg(["max", "idxmax"])
    peak_per_year.columns = ["picco_adulti", "data_picco"]
    print("\nPicco annuale di adulti (indicativo, parametri non calibrati):")
    print(peak_per_year)
    peak_per_year.to_csv("/mnt/user-data/outputs/bologna_picchi_annuali.csv")


if __name__ == "__main__":
    main()
