# run_r_reference.R
#
# Genera una simulazione DI RIFERIMENTO deterministica (stocastico=FALSE)
# usando i dati reali del pacchetto (redlav_2012, sito 4 = Castiglione della
# Pescaia, come nell'esempio del README) e la esporta insieme ai dati meteo
# di input, cosi' da poterla riprodurre 1:1 in Python e fare un diff numerico.
#
# Uso:
#   Rscript run_r_reference.R /percorso/output
#
# Genera in outdir:
#   meteo_reference.csv        (input meteo grezzo usato dalla simulazione)
#   sim_r_population.csv        (output ts_population di riferimento)
#   sim_r_parameters.csv        (output ts_parameter di riferimento)
#   trap_tosc_wmodel_grid.csv / tombino_tosc_wmodel_grid.csv
#   diapause_model_grid.csv
#
# Nota: stocastico=FALSE nella chiamata a biomodel() per eliminare la
# componente Poisson e isolare eventuali discrepanze di formula/integratore.

args <- commandArgs(trailingOnly = TRUE)
outdir <- ifelse(length(args) >= 1, args[1], ".")
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

if (!requireNamespace("rAedesSim", quietly = TRUE)) {
  stop("Installa prima rAedesSim: devtools::install_github('alfcrisci/rAedesSim')")
}

library(rAedesSim)

# ---------------------------------------------------------------------------
# 1. Dati e scenario, identici all'esempio del README (sito 4, tombino)
# ---------------------------------------------------------------------------
data("redlav_2012_meteo", package = "rAedesSim")
data("redlav_2012_monitoring", package = "rAedesSim")
data("tombino_tosc_wmodel", package = "rAedesSim")

site_meteo <- redlav_2012_meteo[[4]]

write.csv(
  data.frame(
    dates = as.character(site_meteo$dates),
    tmed  = site_meteo$tmed,
    tmax  = site_meteo$tmax,
    tmin  = site_meteo$tmin,
    rhum  = site_meteo$urel,
    prec  = site_meteo$prec
  ),
  file.path(outdir, "meteo_reference.csv"),
  row.names = FALSE
)
cat("Esportato: meteo_reference.csv\n")

i_biocontainer_tomb <- biocontainer(
  nrecipients = 1,
  watermodel  = tombino_tosc_wmodel,
  lat = 42.76090556,
  lon = 10.88788889,
  elevation = 5
)

starting_day_simulation <- 61
maxjd <- 140
varianceday <- 15
iniegg <- 400
mean_egg <- 95

i_biometeo_tomb <- biometeo(
  site_meteo,
  i_biocontainer_tomb,
  startday = starting_day_simulation,
  datemax = maxjd,
  varjd = varianceday
)

ini_population <- biopopulation(eggs = 0, larvae = 0, pupae = 0, adults = 0, eggs_diap = iniegg)

i_bioparameters <- bioparameters(
  alfa_l = 0.8,
  alfa_a = 1.8,
  egn = mean_egg,
  l_density = 100
)

# ---------------------------------------------------------------------------
# 2. Simulazione DETERMINISTICA di riferimento (stocastico = FALSE)
# ---------------------------------------------------------------------------
sim_r <- biomodel(
  i_biometeo     = i_biometeo_tomb,
  i_biocontainer = i_biocontainer_tomb,
  i_biopopulation = ini_population,
  i_bioparameters = i_bioparameters,
  stocastic  = FALSE,
  inibition  = TRUE,
  saveparameter = TRUE,
  ID_sim = "r_reference"
)

pop_df <- as.data.frame(sim_r$ts_population)
pop_df$dates <- rownames(pop_df)
write.csv(pop_df, file.path(outdir, "sim_r_population.csv"), row.names = FALSE)
cat("Esportato: sim_r_population.csv\n")

par_df <- as.data.frame(sim_r$ts_parameter)
par_df$dates <- rownames(par_df)
write.csv(par_df, file.path(outdir, "sim_r_parameters.csv"), row.names = FALSE)
cat("Esportato: sim_r_parameters.csv\n")

# ---------------------------------------------------------------------------
# 3. Esporta i modelli statistici fittati (acqua + diapausa) come griglie
# ---------------------------------------------------------------------------
export_water_model <- function(model, outfile) {
  daylength_grid <- seq(8, 16, by = 0.25)
  tmed_grid <- seq(-5, 35, by = 1)
  tmin_grid <- seq(-10, 30, by = 2)
  grid <- expand.grid(daylength = daylength_grid, tmed = tmed_grid, tmin = tmin_grid)
  grid$tmedwater <- tryCatch(
    predict(model, newdata = grid),
    error = function(e) predict(model, newdata = grid[, c("daylength", "tmed")])
  )
  write.csv(grid, file.path(outdir, outfile), row.names = FALSE)
  cat("Esportato:", outfile, "\n")
}

export_water_model(tombino_tosc_wmodel, "tombino_tosc_wmodel_grid.csv")

if (exists("trap_tosc_wmodel") || requireNamespace("rAedesSim", quietly = TRUE)) {
  data("trap_tosc_wmodel", package = "rAedesSim")
  export_water_model(trap_tosc_wmodel, "trap_tosc_wmodel_grid.csv")
}

data("diapause_model", package = "rAedesSim")
photo_grid <- seq(8, 16, by = 0.05)
falling <- predict(diapause_model, data.frame(photo_lacour = photo_grid))
write.csv(
  data.frame(daylength = photo_grid, falling = falling),
  file.path(outdir, "diapause_model_grid.csv"),
  row.names = FALSE
)
cat("Esportato: diapause_model_grid.csv\n")

cat("\nFatto. Copia i file CSV generati accanto a compare_r_python.py e lancia:\n")
cat("  PYTHONPATH=. python3 scripts/compare_r_python.py --datadir <outdir>\n")
