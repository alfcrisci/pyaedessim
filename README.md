# pyaedessim <img src="docs/logo.png" align="right" height="139" alt="pyaedessim logo" />

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24776787.svg)](https://doi.org/10.5281/zenodo.24776787)

Versione Python migliorata di **[rAedesSim](https://github.com/alfcrisci/rAedesSim)**
(Crisci et al., CNR-IBIMET / ASL2 Lucca — progetto REDLAV), per la simulazione
della dinamica di popolazione di *Aedes albopictus* a partire da dati
meteorologici giornalieri.

Oltre al porting del core di rAedesSim, pyaedessim introduce un **bilancio
idrico dinamico del contenitore** (schiusa a impulsi guidata dalla pioggia),
un limite inferiore di volume configurabile (`min_fraction`), un vincolo
pioggia opzionale sull'emergenza dalla diapausa e strumenti per il confronto
numerico diretto con l'implementazione R.

Stato: **funzionante**, in corso di calibrazione/validazione contro l'originale R.

📖 **Manuale d'uso**: [`docs/manuale_uso.md`](docs/manuale_uso.md)
(versione Word: [`docs/pyaedessim_manuale_uso.docx`](docs/pyaedessim_manuale_uso.docx))

## Cosa gira già, end-to-end

```bash
pip install -e .
PYTHONPATH=. python3 scripts/demo_synthetic.py
PYTHONPATH=. python3 -m pytest tests/
```

`demo_synthetic.py` riproduce la struttura dell'esempio operativo del README
R (Castiglione della Pescaia) usando dati meteo sintetici, ed esegue una
simulazione completa stagionale scrivendo un CSV.

## Mappa dei moduli (R -> Python)

| R (rAedesSim)                                   | Python (pyaedessim)         | Stato |
|---------------------------------------------------|------------------------------|-------|
| `trans_rates.r`                                    | `rates.trans_rates`           | ✅ porting diretto |
| `mortality_rate.r`                                 | `rates.mortality_rate`        | ✅ porting diretto (vedi nota `sd`/`air_dryness` sotto) |
| `develop_rate.r`                                   | `rates.develop_rate`          | ✅ porting diretto (vedi nota costante gas `R`) |
| `shoonfield.r` (solo dataset)                      | `rates.shoonfield_rate` (alias) | ✅ |
| `day_length.r`                                     | `daylength.day_length`        | ✅ porting diretto, vettoriale |
| `flag_inib.r`                                      | `diapause.flag_inib`          | ✅ porting diretto |
| `diapause_emergency.r`                             | `diapause.diapause_emergency` | ✅ porting diretto (Normale + truncnorm) + **vincolo pioggia opzionale** (`require_rain`, mirror di Tran et al. 2013/Jia et al. 2016 — assente nell'R originale) |
| `diapause_induction.r`                             | `diapause.diapause_induction` | ⚠️ **placeholder**: usa una logistica al posto del modello `lm` grado 8 fittato in R (vedi sotto) |
| `drydaycons.r`, `weigthdry.r`                      | `meteo.drydaycons`, `meteo.weigthdry` | ✅ porting diretto |
| `meteodata.r`                                      | `meteo.MeteoData`             | ✅ porting sostanziale (senza oggetti `sp`/CRS reprojection) |
| `biocontainer.r`                                   | `container.BioContainer`      | ⚠️ parziale: solo i campi usati dal core pop-dynamics; geometria evaporazione non wired |
| — (nuovo, non in R)                                 | `waterbalance.WaterBalance`   | ✅ **nuovo**: bilancio idrico dinamico (pioggia-riempie/evapora-svuota), collegato al gate di schiusa delle uova non diapausanti — vedi sotto |
| `biometeo.r`                                       | `biometeo.BioMeteo`           | ⚠️ parziale: `tot_evap` non calcolato (vedi sotto) |
| `biopopulation.r`, `bioparameters.r`               | `population.BioPopulation`, `population.BioParameters` | ✅ porting diretto |
| `src/odeparms.c` + loop in `biomodel.r`            | `ode_model._derivs`, `ode_model.simulate` | ✅ porting diretto (vedi nota semantica "ODE algebrica" nel modulo) |
| `psychro_function.r` (evaporazione/psicrometria)   | — | ❌ non portato |
| `biofitmodel.r`, `check_fit_initial.r`, `find_best_monitoring.r` | — | ❌ non ancora portato (grid-search RMSE) |
| `viewwhere.r`, `dygraphs`/`leaflet` output          | — | ❌ non portato (usare `plotly`/`folium` quando serve) |

## Punti che richiedono attenzione prima di usarlo per produzione

1. **Modello acqua (`watermodel`)**: in R è un GAM `mgcv` o `lm` fittato
   (`trap_tosc_wmodel.rda`, `tombino_tosc_wmodel.rda`), binario e non
   leggibile senza R. Ho predisposto:
   - `watermodel.LinearWaterModel` — rifit OLS in Python se hai i dati di
     training originali;
   - `watermodel.CoefficientWaterModel` — carica una griglia di predizioni
     esportata da R (interpolazione lineare su daylength×tmed);
   - `scripts/export_r_models.R` — script da lanciare *con R installato*
     (che tu hai) per esportare la griglia di predizione dei due GAM in CSV.
   Finché non lo fai gira con `IdentityWaterModel` (acqua = aria), che è
   solo un fallback grezzo.

2. **`diapause_induction`**: stessa storia — il modello R è un `lm`
   polinomiale di grado 8 su fotoperiodo (Lacour et al. 2015),
   `data(diapause_model)`. Ho messo un placeholder logistico
   (`DiapauseInductionModel._default_logistic`) qualitativamente simile ma
   **non numericamente equivalente**. Lo script `export_r_models.R` esporta
   anche `diapause_model_grid.csv` — da qui puoi costruire un
   `DiapauseInductionModel.from_polynomial(...)` o un interpolatore fedele.

3. **Costante dei gas in `develop_rate`**: nel file R originale `R` (costante
   universale dei gas) non è mai definita in nessun file del pacchetto — è
   un riferimento a una variabile globale probabilmente definita
   nell'ambiente dell'utente ma mai committata. Ho messo `gas_constant=1.987`
   (cal/(mol·K), coerente con parametri Schoonfield in cal/mol) come default
   esplicito — verifica che sia quello che usavi tu in pratica.

4. **Evaporazione/psicrometria** (`psychro_function.r`, `evaporation_params`):
   non portata. Non è usata dal loop di popolazione in `biomodel.r`, solo
   per reportistica (`tot_evap`), quindi non blocca la dinamica core, ma va
   aggiunta se ti serve il bilancio idrico del contenitore.

5. **Fitting/calibrazione** (`biofitmodel.r`, `check_fit_initial.r`): il
   grid-search su `alpha_larvae`/`alpha_adulti` con minimizzazione RMSE non
   è ancora portato. È il prossimo pezzo naturale da fare, riusando
   `ode_model.simulate` come funzione obiettivo.

6. **Integratore ODE**: uso `scipy.integrate.solve_ivp(method="RK45")` al
   posto di `deSolve::rkMethod("ode45")`. Stessa famiglia (Runge-Kutta
   adattivo, Dormand-Prince/Fehlberg), non bit-identico — per un sistema
   "algebrico" come questo (vedi nota in `ode_model.py`) l'effetto atteso è
   trascurabile, ma andrebbe verificato con un confronto numerico diretto
   contro output R su uno stesso set di parametri.

## Novità: bilancio idrico dinamico del contenitore

Non presente nell'R originale, che assume il contenitore sempre a
`frac_init_vol` di capacità. Aggiunto perché in natura le uova non
diapausanti spesso **non schiudono appena deposte**: restano secche sulle
pareti del contenitore sopra il livello dell'acqua finché una pioggia non
le sommerge di nuovo — un meccanismo di "ripartenza a impulsi" legato agli
eventi di pioggia, non una schiusa continua guidata solo dalla temperatura.

```python
from pyaedessim.waterbalance import WaterBalance

wb = WaterBalance.simulate(
    dates=biometeo.dates, tmed=biometeo.tmed_est, precip=biometeo.prec,
    capacity_ml=container.capacity, catchment_area_cm2=container.base_area,
    initial_fraction=1.0,
)

result = pa.simulate(
    biometeo, population, parameters, container,
    stochastic=False, inibition=True,
    water_balance=wb,          # collega il volume dinamico
    dry_threshold_ml=20,       # sotto questa soglia, schiusa bloccata
)
```

Con `water_balance` fornito:
- il volume usato per l'inibizione da densità larvale (`flag_inib`) è
  quello **reale del giorno**, non più il valore statico fisso
- il tasso di schiusa uova→larve (`f_trans_u2l`) viene **azzerato** quando
  il volume scende alla soglia minima del contenitore (per default,
  `dry_threshold_ml=None` si auto-deriva come
  `container.min_fraction * container.capacity`) — le uova si accumulano
  finché non torna l'acqua, poi schiudono "a impulsi" appena la pioggia
  fa risalire il volume sopra quella soglia. Passa un valore esplicito a
  `dry_threshold_ml` per scollegarlo dal minimo del contenitore.

**Caveat importante**: il modello di evaporazione
(`waterbalance.default_evaporation_mm`) è un placeholder grezzo (scala
linearmente con la temperatura, ~0-2.5mm/giorno), **non** il modello
psicrometrico completo di `psychro_function.r` (mai portato — vedi sopra).
L'ordine di grandezza è plausibile ma non validato. Sostituiscilo passando
`evaporation_fn=...` se hai stime reali di evaporazione per il tuo sito.

Su Bologna 2001-2026 (1.4L, pioggia reale), l'effetto sul picco
bisettimanale 2026 è piccolo (904.15 → 901.51, contenitore sempre
rifornito a sufficienza), ma diventa visibile nei periodi secchi più
lunghi (es. 47 giorni consecutivi sotto soglia nell'estate 2012): le uova
si accumulano durante il periodo secco e schiudono in un impulso di larve
quando la pioggia torna a riempire il contenitore.

### Limite inferiore di volume (`min_fraction`) — opzionale, per qualunque contenitore

`BioContainer.min_fraction` (default `0.0`) è un campo **generico**, non
specifico dei tombini: si applica a qualunque tipo di contenitore. Per
default un contenitore può seccarsi completamente (`min_fraction=0.0`,
comportamento originale) — la possibilità di seccarsi è quindi
un'opzione, non un obbligo. Impostando `min_fraction>0` si dà un fondo
residuo che l'evaporazione non può superare, adatto a qualunque sito che
trattenga acqua in modo permanente (tombini/pozzetti stradali con
sifone, ma anche altri contenitori con drenaggio imperfetto):

```python
# esempio 1: vaso da giardino, può seccarsi del tutto (default)
vaso = pa.BioContainer(type="Vaso da giardino", capacity=1000, min_fraction=0.0, ...)

# esempio 2: tombino, non scende mai sotto il 10% della capacità
tombino = pa.BioContainer(type="Tombino", capacity=1400, min_fraction=0.10, ...)

wb = WaterBalance.simulate(..., min_fraction=container.min_fraction)
```

Con un fondo che non si prosciuga, il gate "container secco" per la
schiusa (`dry_threshold_ml`, ora auto-derivato da `min_fraction`) blocca
la schiusa esattamente quando il volume è **alla soglia minima** (durante
i periodi secchi prolungati, dato che l'evaporazione lo tiene fermo lì),
e la sblocca — con un impulso di ripartenza — non appena una pioggia lo
fa risalire anche di poco sopra quella soglia. In parallelo, il volume
residuo più piccolo durante i periodi secchi concentra le larve
sopravvissute, facendo scattare più facilmente anche il freno di densità
(`flag_inib`). I due meccanismi agiscono insieme: densità durante la
siccità, ripartenza a impulsi alla prima pioggia utile.
Verificato su Bologna 2001-2026: con popolazione iniziale realistica, il
freno di densità si attiva in 126 giorni sparsi su 16 anni diversi,
concentrati proprio nelle estati più calde e secche (2003, 2012, 2017,
2022); nello stesso periodo, la schiusa resta bloccata durante le
finestre di stallo a 140mL e riparte visibilmente entro 1-2 giorni dalla
prima pioggia significativa (es. 31 agosto → 1 settembre 2012).

## Come verificare la fedeltà numerica rispetto a R

Pronto un flusso a due comandi. Sullo stesso scenario del README R
(sito 4 REDLAV 2012, Castiglione della Pescaia, tombino), deterministico
(`stocastico=FALSE`, niente rumore Poisson, così eventuali differenze sono
solo di formula/integratore, non campionamento).

**1. Sul lato R** (dove hai `rAedesSim` installato):

```bash
Rscript scripts/run_r_reference.R /tmp/r_export
```

Genera in `/tmp/r_export/`:
- `meteo_reference.csv` — dati meteo grezzi usati (sito 4, redlav_2012)
- `sim_r_population.csv` / `sim_r_parameters.csv` — output R deterministico
- `tombino_tosc_wmodel_grid.csv`, `trap_tosc_wmodel_grid.csv` — griglie di
  predizione dei modelli GAM acqua fittati
- `diapause_model_grid.csv` — griglia del modello `lm` di induzione diapausa

**2. Sul lato Python**:

```bash
PYTHONPATH=. python3 scripts/compare_r_python.py --datadir /tmp/r_export
```

Ricostruisce lo stesso scenario usando le griglie esportate al posto dei
placeholder (`CoefficientWaterModel`, `DiapauseInductionModel.from_csv_grid`),
lancia `simulate(..., stochastic=False)` e stampa un report colonna-per-
colonna (max/mean diff assoluta, diff % relativa, correlazione) più un CSV
di dettaglio giorno-per-giorno (`compare_r_python_diff.csv`) per capire
*dove* eventuali divergenze si accumulano nel tempo.

Ho già verificato la meccanica di caricamento/esecuzione di questo script
con dati fittizi (senza R): gira senza errori end-to-end. Manca solo che tu
lanci `run_r_reference.R` per avere i numeri veri da confrontare.

## Dati di esempio: Bologna 2001-2026

Nella cartella `data/` ci sono le serie giornaliere di Bologna
(1 gennaio 2001 – 23 agosto 2026, 9366 giorni), in due formati:

| File | Contenuto |
|------|-----------|
| `temperature_bologna.xlsx` / `.rds` | `Data`, `Temperatura media`, `Temperatura massima`, `Temperatura minima` (°C), `Stagione` |
| `precipitazioni_bologna.xlsx` / `.rds` | `Data`, `Precipitazioni (mm)`, `Stagione` |

Gli `.rds` sono `data.frame` R nativi (`Data` di classe `Date`, `Stagione`
factor), pronti per l'uso con rAedesSim:

```r
tbo <- readRDS("data/temperature_bologna.rds")
pbo <- readRDS("data/precipitazioni_bologna.rds")
```

In Python: `pd.read_excel("data/temperature_bologna.xlsx")`, oppure
`PYTHONPATH=. python3 scripts/run_bologna_1_4L_shade.py` per la simulazione
completa (contenitore 1.4 L in ombra; output in `outputs/`).

## Struttura del pacchetto

```
pyaedessim/
├── rates.py        # trans_rates, mortality_rate, develop_rate
├── daylength.py     # day_length astronomico
├── diapause.py       # diapause_induction, diapause_emergency, flag_inib
├── population.py     # BioPopulation, BioParameters
├── container.py      # BioContainer
├── watermodel.py     # interfaccia modello acqua (sostituisce mgcv::gam)
├── meteo.py           # MeteoData, drydaycons, weigthdry
├── biometeo.py        # BioMeteo (merge meteo + container + diapausa)
└── ode_model.py       # sistema ODE (odeparms.c) + loop giornaliero (biomodel.r)
scripts/
├── export_r_models.R    # esporta GAM/lm fittati da R in CSV (versione standalone)
├── run_r_reference.R     # genera scenario+simulazione R di riferimento deterministica
├── compare_r_python.py   # confronto numerico R vs Python (diff colonna per colonna)
└── demo_synthetic.py     # esempio end-to-end con dati sintetici
tests/
└── test_rates.py       # test di base sulle funzioni pure
data/                   # serie meteo Bologna 2001-2026 (xlsx + rds)
docs/                   # manuale d'uso (md + docx)
```

## Licenza

Distribuito con licenza **GNU General Public License v3.0** — vedi [`LICENSE`](LICENSE).

## Prossimi passi consigliati

1. Lanciare `scripts/export_r_models.R` (hai R installato) per estrarre i
   due modelli acqua e il modello di diapausa induction.
2. Caricarli in `CoefficientWaterModel`/`DiapauseInductionModel.from_polynomial`
   e ripetere il confronto numerico R-vs-Python descritto sopra.
3. Portare `biofitmodel.r`/`check_fit_initial.r` (grid-search RMSE) una volta
   che il core è validato.
4. Decidere se serve il bilancio idrico/evaporativo (`psychro_function.r`)
   o se per gli usi attuali (Osservatorio Toscana, forecast operativo) non
   è necessario.
