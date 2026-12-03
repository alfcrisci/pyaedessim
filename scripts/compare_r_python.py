"""
Confronto numerico Python vs R.

Carica l'output di ``run_r_reference.R`` (meteo + simulazione R
deterministica + griglie dei modelli statistici) e riproduce la stessa
simulazione in Python con ``stochastic=False``, poi fa un diff colonna per
colonna.

Uso:
    PYTHONPATH=. python3 scripts/compare_r_python.py --datadir /percorso/output

Richiede che tu abbia prima lanciato (in R, con rAedesSim installato):
    Rscript scripts/run_r_reference.R /percorso/output
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

import pyaedessim as pa
from pyaedessim.watermodel import CoefficientWaterModel
from pyaedessim.diapause import DiapauseInductionModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datadir", required=True, help="Cartella con i CSV esportati da run_r_reference.R")
    args = parser.parse_args()
    d = args.datadir

    meteo_path = os.path.join(d, "meteo_reference.csv")
    sim_r_pop_path = os.path.join(d, "sim_r_population.csv")
    water_grid_path = os.path.join(d, "tombino_tosc_wmodel_grid.csv")
    diapause_grid_path = os.path.join(d, "diapause_model_grid.csv")

    for p in (meteo_path, sim_r_pop_path):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Manca {p}. Hai lanciato prima 'Rscript scripts/run_r_reference.R {d}'?"
            )

    # --- ricostruzione dello stesso identico scenario in Python ---
    meteo = pa.MeteoData.from_csv(
        meteo_path, station_name="redlav_2012_site4", lat=42.76090556, lon=10.88788889, elevation=5
    )

    watermodel = (
        CoefficientWaterModel.from_csv(water_grid_path)
        if os.path.exists(water_grid_path)
        else None
    )
    if watermodel is None:
        print(f"[WARN] {water_grid_path} non trovato: uso IdentityWaterModel (acqua=aria).")
        from pyaedessim.watermodel import IdentityWaterModel
        watermodel = IdentityWaterModel()

    diapause_model = (
        DiapauseInductionModel.from_csv_grid(diapause_grid_path)
        if os.path.exists(diapause_grid_path)
        else None
    )
    if diapause_model is None:
        print(f"[WARN] {diapause_grid_path} non trovato: uso il placeholder logistico.")

    container = pa.BioContainer(
        nrecipients=1, lat=42.76090556, lon=10.88788889, elevation=5, watermodel=watermodel,
    )

    biometeo = pa.BioMeteo.build(
        meteo, container,
        startday=61, datemax=140, varjd=15,
        diapause_induction_model=diapause_model,
    )

    population = pa.BioPopulation(eggs=0, larvae=0, pupae=0, adults=0, eggs_diap=400)
    parameters = pa.BioParameters(alfa_l=0.8, alfa_a=1.8, egn=95, l_density=100)

    result = pa.simulate(
        biometeo, population, parameters, container,
        stochastic=False, inibition=True, id_sim="py_reference",
    )

    # --- confronto ---
    sim_r = pd.read_csv(sim_r_pop_path)
    sim_r["dates"] = pd.to_datetime(sim_r["dates"])
    sim_r = sim_r.set_index("dates")

    sim_py = result.ts_population.copy()

    common_cols = [c for c in ["eggs", "diapausant_eggs", "larvae", "pupae", "adult", "full_eggs"] if c in sim_r.columns and c in sim_py.columns]
    common_idx = sim_r.index.intersection(sim_py.index)

    print(f"\nGiorni R: {len(sim_r)}  |  Giorni Python: {len(sim_py)}  |  Comuni: {len(common_idx)}")
    print(f"Colonne confrontate: {common_cols}\n")

    report = []
    for col in common_cols:
        r_vals = sim_r.loc[common_idx, col].to_numpy(dtype=float)
        py_vals = sim_py.loc[common_idx, col].to_numpy(dtype=float)
        diff = py_vals - r_vals
        denom = np.maximum(np.abs(r_vals), 1e-9)
        report.append(
            {
                "colonna": col,
                "max_abs_diff": np.nanmax(np.abs(diff)),
                "mean_abs_diff": np.nanmean(np.abs(diff)),
                "max_rel_diff_%": np.nanmax(np.abs(diff) / denom) * 100,
                "corr": np.corrcoef(r_vals, py_vals)[0, 1] if np.std(r_vals) > 0 and np.std(py_vals) > 0 else np.nan,
            }
        )

    report_df = pd.DataFrame(report).set_index("colonna")
    pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
    print(report_df)

    out_csv = os.path.join(d, "compare_r_python_diff.csv")
    merged = sim_r.loc[common_idx, common_cols].add_suffix("_r").join(
        sim_py.loc[common_idx, common_cols].add_suffix("_py")
    )
    merged.to_csv(out_csv)
    print(f"\nDettaglio giorno-per-giorno salvato in: {out_csv}")


if __name__ == "__main__":
    main()
