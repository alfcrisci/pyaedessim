Manuale d'uso di pyaedessim

*Simulazione della dinamica di popolazione di Aedes albopictus da dati
CSV locali o da Open-Meteo*

1\. Installazione

pip install -e /percorso/a/pyaedessim

\# oppure, se lavori direttamente nella cartella del pacchetto:

cd pyaedessim

pip install -e .

Dipendenze richieste: numpy, pandas, scipy. Per il percorso Open-Meteo
serve anche requests.

2\. Due percorsi per i dati meteo

pyaedessim ha bisogno di una serie giornaliera di temperatura (media,
massima, minima) ed eventualmente precipitazione. Puoi fornirla in due
modi: da file CSV/Excel già pronti (percorso A), oppure scaricandola
direttamente da Open-Meteo via API (percorso B).

Percorso A — dati da CSV/Excel locali

2.1 Formato atteso

Il caricatore MeteoData.from_dataframe si aspetta queste colonne (i nomi
italiani vengono rinominati automaticamente):

- Data → dates (qualunque formato data leggibile da pandas)

- Temperatura media → tmed (°C)

- Temperatura massima → tmax (°C, opzionale)

- Temperatura minima → tmin (°C, opzionale)

- Precipitazioni (mm) → prec (mm, opzionale ma necessaria per i vincoli
  pioggia — sezione 4)

2.2 Esempio

import numpy as np

import pandas as pd

import pyaedessim as pa

tdf = pd.read_excel("temperature_bologna.xlsx")

tdf = tdf.rename(columns={

"Data": "dates",

"Temperatura media": "tmed",

"Temperatura massima": "tmax",

"Temperatura minima": "tmin",

})

tdf\["dates"\] = pd.to_datetime(tdf\["dates"\])

pdf = pd.read_excel("precipitazioni_bologna.xlsx")

pdf = pdf.rename(columns={"Data": "dates", "Precipitazioni (mm)":
"prec"})

pdf\["dates"\] = pd.to_datetime(pdf\["dates"\])

df = tdf.merge(pdf\[\["dates", "prec"\]\], on="dates", how="left")

df = df.sort_values("dates").reset_index(drop=True)

df\["rhum"\] = np.nan \# se non disponibile, va bene: default a 60% nei
calcoli

meteo = pa.MeteoData.from_dataframe(

df, station_name="Bologna", lat=44.4949, lon=11.3426, elevation=54,

)

print(meteo.ndays, meteo.dates.min(), meteo.dates.max())

Se hai già un unico file con temperatura e precipitazione insieme, salta
il merge e usa direttamente MeteoData.from_dataframe(df, ...) o
MeteoData.from_csv(percorso, ...).

Percorso B — dati da Open-Meteo (API storica e previsionale)

Open-Meteo (https://open-meteo.com) offre un'API gratuita, senza
necessità di chiave per uso non commerciale, con due endpoint utili:

- Archive API (storico, rianalisi ERA5):
  archive-api.open-meteo.com/v1/archive — per calibrazione e validazione
  su serie passate

- Forecast API (previsione, fino a 16 giorni):
  api.open-meteo.com/v1/forecast — per uso operativo a breve termine

**Nota:** verifica sempre i nomi esatti delle variabili giornaliere
sulla documentazione corrente (open-meteo.com/en/docs), che può
evolvere. Il codice sotto usa i nomi standard al momento della stesura
di questo manuale; se una chiamata fallisce, controlla prima la risposta
JSON grezza.

2.3 Funzione di caricamento storico (Archive API)

import requests

import pandas as pd

import numpy as np

def fetch_openmeteo_archive(lat, lon, start_date, end_date,
timezone="Europe/Rome"):

"""Scarica temperatura e precipitazione storiche da Open-Meteo

(rianalisi ERA5) in un DataFrame gia' compatibile con

pyaedessim.MeteoData.from_dataframe.

"""

url = "https://archive-api.open-meteo.com/v1/archive"

params = {

"latitude": lat,

"longitude": lon,

"start_date": start_date, \# "AAAA-MM-GG"

"end_date": end_date,

"daily": ",".join(\[

"temperature_2m_mean",

"temperature_2m_max",

"temperature_2m_min",

"precipitation_sum",

\]),

"timezone": timezone,

}

r = requests.get(url, params=params, timeout=60)

r.raise_for_status()

daily = r.json()\["daily"\]

df = pd.DataFrame({

"dates": pd.to_datetime(daily\["time"\]),

"tmed": daily\["temperature_2m_mean"\],

"tmax": daily\["temperature_2m_max"\],

"tmin": daily\["temperature_2m_min"\],

"prec": daily\["precipitation_sum"\],

})

\# fallback: se la variabile "mean" non fosse disponibile per il periodo

\# richiesto, ricalcola come media di tmax/tmin

if df\["tmed"\].isna().all():

df\["tmed"\] = (df\["tmax"\] + df\["tmin"\]) / 2

return df

2.4 Esempio: calibrazione su storico Open-Meteo

import pyaedessim as pa

from pyaedessim.watermodel import DampedShadeWaterModel

df = fetch_openmeteo_archive(

lat=44.4949, lon=11.3426,

start_date="2010-01-01", end_date="2020-12-31",

)

meteo = pa.MeteoData.from_dataframe(

df, station_name="Bologna_openmeteo", lat=44.4949, lon=11.3426,
elevation=54,

)

container = pa.BioContainer(

type="Tombino", capacity=1400, init_vol=1400, frac_init_vol=1.0,

min_fraction=0.10, surface_area=200,

lat=44.4949, lon=11.3426, elevation=54,

watermodel=DampedShadeWaterModel(inertia_days=3, shade_offset=-0.5),

)

biometeo = pa.BioMeteo.build(meteo, container, startday=1, datemax=110,
varjd=15, require_rain=True)

population = pa.BioPopulation(eggs=2000, larvae=0, pupae=0, adults=0,
eggs_diap=2000)

parameters = pa.BioParameters(alfa_l=1.0, alfa_a=1.6, egn=95,
l_density=100)

result = pa.simulate(biometeo, population, parameters, container,
stochastic=False, inibition=True)

result.ts_population.to_csv("bologna_openmeteo_simulazione.csv")

2.5 Funzione di caricamento previsionale (Forecast API)

Per un uso operativo a breve termine (prossimi giorni), sostituisci
l'endpoint:

def fetch_openmeteo_forecast(lat, lon, forecast_days=16,
timezone="Europe/Rome"):

url = "https://api.open-meteo.com/v1/forecast"

params = {

"latitude": lat,

"longitude": lon,

"daily": ",".join(\[

"temperature_2m_mean",

"temperature_2m_max",

"temperature_2m_min",

"precipitation_sum",

\]),

"forecast_days": forecast_days,

"timezone": timezone,

}

r = requests.get(url, params=params, timeout=60)

r.raise_for_status()

daily = r.json()\["daily"\]

return pd.DataFrame({

"dates": pd.to_datetime(daily\["time"\]),

"tmed": daily\["temperature_2m_mean"\],

"tmax": daily\["temperature_2m_max"\],

"tmin": daily\["temperature_2m_min"\],

"prec": daily\["precipitation_sum"\],

})

Per un uso operativo continuativo, tieni presente che la Forecast API
copre solo pochi giorni: va tipicamente concatenata a una serie storica
(Archive API o CSV locale) per fornire a BioMeteo.build() il contesto
stagionale necessario (fotoperiodo, stato di diapausa pregresso), non
solo la finestra previsionale isolata.

3\. Costruzione dello scenario

Indipendentemente dalla fonte dati, gli oggetti successivi sono
identici. Il contenitore (BioContainer) definisce il sito riproduttivo:

container = pa.BioContainer(

type="Tombino", \# etichetta libera

capacity=1400, \# mL (1.4 L)

init_vol=1400,

frac_init_vol=1.0, \# riempimento iniziale (frazione di capacity)

min_fraction=0.10, \# 0.0 = puo' seccare del tutto; \>0 = fondo residuo
(es. tombini)

surface_area=200, \# cm^2, area di raccolta pioggia

lat=44.4949, lon=11.3426, elevation=54,

watermodel=DampedShadeWaterModel(inertia_days=3, shade_offset=-0.5),

)

4\. Bilancio idrico e vincoli pioggia (opzionali)

Due meccanismi opzionali, entrambi disattivati di default per
compatibilità con l'rAedesSim originale, richiedono la colonna prec
popolata:

- require_rain=True in BioMeteo.build(...) — la schiusa primaverile
  dalla diapausa attende la prima pioggia della finestra

- water_balance=... in pa.simulate(...) — bilancio idrico giornaliero
  dinamico (pioggia riempie, evaporazione svuota), con blocco/ripartenza
  della schiusa uova→larve legato al livello dell'acqua

from pyaedessim.waterbalance import WaterBalance

wb = WaterBalance.simulate(

dates=biometeo.dates, tmed=biometeo.tmed_est, precip=biometeo.prec,

capacity_ml=container.capacity, catchment_area_cm2=container.base_area,

initial_fraction=1.0, min_fraction=container.min_fraction,

)

result = pa.simulate(

biometeo, population, parameters, container,

stochastic=False, inibition=True, water_balance=wb,

)

5\. Calibrazione (grid-search)

Per trovare i parametri di competizione che fanno coincidere un picco
simulato con un target osservato:

res = pa.grid_search_peak_target(

biometeo, container, population,

target_value=900, target_year=2026,

alfa_l_range=\[0.6, 0.8, 1.0\], alfa_a_range=\[1.2, 1.6, 2.0\],

window="15D", output_col="oviposition", agg="sum",

)

print(res.best_parameters, res.best_metric)

6\. Interpretazione dell'output

result.ts_population e' un DataFrame indicizzato per data, con colonne:

- eggs, diapausant_eggs, larvae, pupae, adult — conteggi standing per
  stadio

- oviposition — nuove uova deposte quel giorno (proxy della cattura in
  ovitrappola)

- water_volume_ml — presente solo se e' stato passato water_balance

Aggregazioni tipiche (bisettimanale, per anno, per coppie di settimane
ISO):

bw = result.ts_population\["oviposition"\].resample("15D").sum()

picco_annuo =
result.ts_population.groupby(result.ts_population.index.year)\["adult"\].max()

7\. Riferimenti

Per il dettaglio delle formule e delle estensioni rispetto all'rAedesSim
originale (bilancio idrico, vincolo pioggia, calibrazione), vedi il
documento “pyaedessim: un modello meccanicistico Python per la dinamica
di popolazione di Aedes albopictus” e il README del pacchetto.
