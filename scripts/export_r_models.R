# export_r_models.R
#
# Da eseguire con R + rAedesSim installato, per esportare i modelli
# statistici fittati (mgcv::gam / lm) contenuti negli oggetti .rda in
# forma portabile (CSV / JSON) da caricare in pyaedessim via
# watermodel.CoefficientWaterModel o diapause.DiapauseInductionModel.
#
# Uso:
#   Rscript export_r_models.R /percorso/output
#
# Genera:
#   trap_tosc_wmodel_grid.csv     (daylength, tmed, tmin, tmedwater predetto)
#   tombino_tosc_wmodel_grid.csv  (idem)
#   diapause_model_grid.csv       (daylength, falling %)

args <- commandArgs(trailingOnly = TRUE)
outdir <- ifelse(length(args) >= 1, args[1], ".")
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

if (!requireNamespace("rAedesSim", quietly = TRUE)) {
  stop("Installa prima rAedesSim: devtools::install_github('alfcrisci/rAedesSim')")
}

library(rAedesSim)

export_water_model <- function(model_name, outfile) {
  data(list = model_name, package = "rAedesSim")
  model <- get(model_name)

  # Griglia di predizione: adattare i range ai dati osservati reali.
  daylength_grid <- seq(8, 16, by = 0.25)
  tmed_grid <- seq(-5, 35, by = 1)
  tmin_grid <- seq(-10, 30, by = 2)

  grid <- expand.grid(daylength = daylength_grid, tmed = tmed_grid, tmin = tmin_grid)
  grid$tmedwater <- tryCatch(
    predict(model, newdata = grid),
    error = function(e) {
      # alcuni modelli usano solo daylength+tmed, non tmin
      predict(model, newdata = grid[, c("daylength", "tmed")])
    }
  )
  write.csv(grid, file.path(outdir, outfile), row.names = FALSE)
  cat("Esportato:", outfile, "\n")
}

export_water_model("trap_tosc_wmodel", "trap_tosc_wmodel_grid.csv")
export_water_model("tombino_tosc_wmodel", "tombino_tosc_wmodel_grid.csv")

# --- diapause_model (lm polinomiale grado 8 su photoperiod) ---
data("diapause_model", package = "rAedesSim")
photo_grid <- seq(8, 16, by = 0.05)
falling <- predict(diapause_model, data.frame(photo_lacour = photo_grid))
write.csv(
  data.frame(daylength = photo_grid, falling = falling),
  file.path(outdir, "diapause_model_grid.csv"),
  row.names = FALSE
)
cat("Esportato: diapause_model_grid.csv\n")

# In alternativa, se il modello e' un lm/glm semplice, i coefficienti puri:
if (inherits(diapause_model, "lm") && !inherits(diapause_model, "gam")) {
  write.csv(
    data.frame(term = names(coef(diapause_model)), coefficient = coef(diapause_model)),
    file.path(outdir, "diapause_model_coefficients.csv"),
    row.names = FALSE
  )
  cat("Esportato: diapause_model_coefficients.csv\n")
}
