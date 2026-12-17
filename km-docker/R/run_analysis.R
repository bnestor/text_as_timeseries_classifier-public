# =========================================================
# LOAD FUNCTIONS
# =========================================================
source("/app/R/km_functions.R")
# =========================================================
# PARSE COMMAND LINE ARGUMENTS
# Usage:
#   Rscript run_analysis.R \
#     --cohort /data/real "Real" false \
#     --cohort /data/synth "Synthetic" true \
#     --index MEDICATION \
#     --death MEDS_DEATH \
#     --horizons 1,3,5 \
#     --output /outputs
# =========================================================
args <- commandArgs(trailingOnly = TRUE)

if (length(args) == 0 || "--help" %in% args) {
  cat("
Usage:
  Rscript run_analysis.R [options]

Required (at least one --cohort):
  --cohort <path> <label> <synthetic>
        Path to folder of patient .txt files, display label,
        and whether files are synthetic (true/false).
        Repeat for each cohort group.

Optional:
  --index   <pattern>    Event code pattern for index date (default: MEDICATION)
  --death   <pattern>    Event code pattern for death (default: MEDS_DEATH)
  --horizons <n,n,n>     Comma-separated restricted horizons in years (default: 1,3,5)
  --output  <path>       Output directory for PNGs (default: /outputs)
  --help                 Show this message

Example:
  Rscript run_analysis.R \\
    --cohort /data/real 'Real patients' false \\
    --cohort /data/synth 'Synthetic' true \\
    --index MEDICATION \\
    --death MEDS_DEATH \\
    --horizons 1,3,5 \\
    --output /outputs
")
  quit(status = 0)
}

# -----------------------------------
# defaults
# -----------------------------------
index_event_pattern <- "MEDICATION"
death_pattern       <- "MEDS_DEATH"
horizons            <- c(1, 3, 5)
output_dir          <- "/outputs"
cohort_list         <- list()

# -----------------------------------
# parse
# -----------------------------------
i <- 1
while (i <= length(args)) {

  flag <- args[i]

  if (flag == "--cohort") {
    # expects three values: path label synthetic
    if (i + 3 > length(args)) {
      stop("--cohort requires three arguments: <path> <label> <synthetic>")
    }
    cohort_list[[length(cohort_list) + 1]] <- list(
      path      = args[i + 1],
      label     = args[i + 2],
      synthetic = tolower(args[i + 3]) %in% c("true", "1", "yes")
    )
    i <- i + 4

  } else if (flag == "--index") {
    index_event_pattern <- args[i + 1]
    i <- i + 2

  } else if (flag == "--death") {
    death_pattern <- args[i + 1]
    i <- i + 2

  } else if (flag == "--horizons") {
    horizons <- as.numeric(
      strsplit(args[i + 1], ",")[[1]]
    )
    i <- i + 2

  } else if (flag == "--output") {
    output_dir <- args[i + 1]
    i <- i + 2

  } else {
    stop(paste("Unknown argument:", flag, "\nRun with --help for usage."))
  }
}

if (length(cohort_list) == 0) {
  stop("At least one --cohort must be specified. Run with --help for usage.")
}

if (length(cohort_list) < 2) {
  stop("At least two --cohort groups are required for a survival comparison.")
}

# =========================================================
# ECHO CONFIGURATION
# =========================================================
cat("\n====================================\n")
cat("SURVIVAL ANALYSIS CONFIGURATION\n")
cat("====================================\n")
cat("Cohorts:\n")
for (ch in cohort_list) {
  cat(sprintf(
    "  %-30s  path: %s  synthetic: %s\n",
    ch$label, ch$path, ch$synthetic
  ))
}
cat("Index event pattern :", index_event_pattern, "\n")
cat("Death pattern       :", death_pattern, "\n")
cat("Horizons (years)    :", paste(horizons, collapse = ", "), "\n")
cat("Output directory    :", output_dir, "\n")

# =========================================================
# BUILD SURVIVAL DATASETS
# =========================================================
all_survival <- list()

for (i in seq_along(cohort_list)) {

  ch <- cohort_list[[i]]

  cat("\n====================================\n")
  cat("Processing:", ch$label, "\n")
  cat("====================================\n")

  if (!dir.exists(ch$path)) {
    stop(paste("Cohort path does not exist:", ch$path))
  }

  df <- read_patient_files(ch$path)

  cat("Files found:", nrow(df), "\n")

  events <- extract_events(df, synthetic = ch$synthetic)

  surv_df <- build_survival_dataset(
    events_df           = events,
    group_name          = ch$label,
    index_event_pattern = index_event_pattern,
    death_pattern       = death_pattern
  )

  cat("Patients with valid survival time:", nrow(surv_df), "\n")

  all_survival[[i]] <- surv_df
}

# =========================================================
# COMBINE ALL COHORTS
# =========================================================
km_data <- bind_rows(all_survival)

cat("\n====================================\n")
cat("Total patients:", nrow(km_data), "\n")

# =========================================================
# RUN ANALYSES
# =========================================================
results <- run_horizon_analysis(
  km_data    = km_data,
  horizons   = horizons,
  output_dir = output_dir
)

# =========================================================
# PRINT SUMMARY
# =========================================================
cat("\n====================================\n")
cat("SURVIVAL ANALYSIS COMPLETE\n")
cat("====================================\n")
cat("Generated outputs:\n")
cat("  - km_full.png\n")
for (h in horizons) {
  cat(sprintf("  - km_%dyr.png\n", h))
}
cat("\nSaved to:", output_dir, "\n\n")
