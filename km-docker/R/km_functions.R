# =========================================================
# LIBRARIES
# =========================================================
library(survival)
library(tidyverse)
library(survminer)
library(cowplot)

# =========================================================
# IBM COLOURBLIND PALETTE
# =========================================================
IBM_palette <- c(
  "#FFB000", # yellow
  "#648FFF", # blue
  "#785EF0", # purple
  "#DC267F", # magenta
  "#FE6100"  # orange
)

# =========================================================
# READ PATIENT FILES
# =========================================================
read_patient_files <- function(path) {

  files <- list.files(
    path,
    pattern = "\\.txt$",
    full.names = TRUE
  )

  tibble(
    file = basename(files),
    text = map_chr(files, readr::read_file)
  )
}

# =========================================================
# EXTRACT EVENTS
# =========================================================
extract_events <- function(
    df,
    synthetic = FALSE
) {

  if (!synthetic) {

    events <- df %>%

      mutate(
        event_text = str_extract(
          text,
          "(?s)(?<=<event>).*?(?=</event>)"
        )
      ) %>%

      mutate(
        lines = str_split(event_text, "\n")
      ) %>%

      unnest(lines) %>%

      filter(lines != "") %>%

      separate(
        lines,
        into = c(
          "time",
          "code",
          "numeric_value"
        ),
        sep = ",",
        fill = "right"
      ) %>%

      filter(time != "time") %>%

      mutate(
        time_date = as.Date(time)
      )

  } else {

    events <- df %>%

      mutate(
        text = str_replace_all(
          text,
          "<static>",
          ""
        ),

        text = str_replace_all(
          text,
          "</static>",
          ""
        ),

        event_text = str_split_fixed(
          text,
          "<event>",
          2
        )[, 2]
      ) %>%

      mutate(
        lines = str_split(
          event_text,
          "\n"
        )
      ) %>%

      unnest(lines) %>%

      filter(
        lines != "",
        lines != "time,code,numeric_value"
      ) %>%

      separate(
        lines,
        into = c(
          "time",
          "code",
          "numeric_value"
        ),
        sep = ",",
        fill = "right"
      ) %>%

      mutate(
        time_date = as.Date(
          substr(time, 1, 10)
        )
      ) %>%

      group_by(file) %>%

      mutate(

        birth_date = min(
          time_date[
            str_detect(
              code,
              "MEDS_BIRTH"
            )
          ],
          na.rm = TRUE
        )

      ) %>%

      filter(
        time_date >= birth_date
      ) %>%

      ungroup()
  }

  return(events)
}

# =========================================================
# BUILD SURVIVAL DATASET
# =========================================================
build_survival_dataset <- function(
    events_df,
    group_name,
    index_event_pattern = "MEDICATION",
    death_pattern = "MEDS_DEATH"
) {

  surv_df <- events_df %>%

    group_by(file) %>%

    summarise(

      index_date = min(
        time_date[
          str_detect(
            code,
            index_event_pattern
          )
        ],
        na.rm = TRUE
      ),

      death_date = min(
        time_date[
          str_detect(
            code,
            death_pattern
          )
        ],
        na.rm = TRUE
      ),

      last_followup_date = max(
        time_date,
        na.rm = TRUE
      ),

      final_date = if_else(
        is.infinite(death_date),
        last_followup_date,
        death_date
      ),

      .groups = "drop"
    ) %>%

    mutate(

      time = as.numeric(
        final_date - index_date
      ) / 365.25,

      event = if_else(
        is.infinite(death_date),
        0,
        1
      ),

      group = group_name
    ) %>%

    filter(
      !is.na(time),
      time > 0
    )

  return(surv_df)
}

# =========================================================
# DISCRETIZE TIME
# Privacy-preserving time discretization scaled to horizon.
# For full follow-up (horizon = NULL): floor to nearest year.
# For short horizons: finer resolution to keep curves meaningful.
#   <= 1 year  -> floor to nearest month
#   <= 3 years -> floor to nearest quarter
#   >  3 years -> floor to nearest year
# The log-rank test always runs on the same discretized time
# that is displayed, to avoid leaking information through the
# p-value.
# =========================================================
discretize_time <- function(time, horizon_years = NULL) {

  if (is.null(horizon_years) || horizon_years > 3) {
    # full follow-up or long horizon: year resolution
    floor(time)

  } else if (horizon_years <= 1) {
    # 1-year horizon: month resolution (1/12 year steps)
    floor(time * 12) / 12

  } else {
    # 2-3 year horizon: quarter resolution (1/4 year steps)
    floor(time * 4) / 4
  }
}

# =========================================================
# COMPUTE KEPT YEARS
# Determines which x-axis tick marks to display in the risk
# table of the full follow-up plot, based on two criteria:
#   1. At least min_at_risk patients remain (suppresses small
#      cells for privacy).
#   2. At least min_delta patients were lost since the last
#      displayed tick (avoids redundant labels).
# The intersection across groups is taken so every displayed
# tick is valid for all groups simultaneously.
# Note: if one group is much smaller it will silently suppress
# ticks for all groups — check survivor_counts if labels are
# sparser than expected.
# =========================================================
compute_kept_years <- function(
    km_data,
    min_at_risk = 10,
    min_delta = 10
) {

  all_years <- 0:floor(max(km_data$time_fit))

  groups <- unique(km_data$group)

  # -----------------------------------
  # count survivors at each year per group
  # -----------------------------------
  survivor_counts <- map_dfr(
    all_years,
    function(yr) {
      map_dfr(
        groups,
        function(grp) {
          n <- km_data %>%
            filter(
              group == grp,
              time_fit >= yr
            ) %>%
            nrow()

          tibble(
            year = yr,
            group = grp,
            n_at_risk = n
          )
        }
      )
    }
  )

  # -----------------------------------
  # per-group filter
  # -----------------------------------
  keep_years_per_group <- function(counts, grp) {
    counts %>%
      filter(group == grp) %>%
      arrange(year) %>%
      filter(n_at_risk >= min_at_risk) %>%
      mutate(delta = abs(n_at_risk - lag(n_at_risk))) %>%
      filter(is.na(delta) | delta >= min_delta) %>%
      pull(year)
  }

  kept_per_group <- map(
    groups,
    ~ keep_years_per_group(survivor_counts, .x)
  )

  # -----------------------------------
  # intersection: only ticks valid for all groups
  # -----------------------------------
  kept_years <- sort(
    Reduce(intersect, kept_per_group)
  )

  max_year <- survivor_counts %>%
    filter(n_at_risk >= min_at_risk) %>%
    pull(year) %>%
    max()

  kept_years <- kept_years[kept_years <= max_year]

  return(
    list(
      kept_years = kept_years,
      max_year = max_year,
      survivor_counts = survivor_counts
    )
  )
}

# =========================================================
# FULL FOLLOW-UP KM PLOT
# Time is floored to the nearest year for privacy preservation.
# Log-rank p-value is computed on the same floored time.
# =========================================================
create_full_km_plot <- function(
    km_data,
    title_text = "Full follow-up"
) {

  # -----------------------------------
  # discretize to yearly resolution
  # -----------------------------------
  km_data <- km_data %>%
    mutate(
      time_fit = discretize_time(time, horizon_years = NULL)
    )
  # -----------------------------------
  # compute kept years for risk table
  # -----------------------------------
  axis_info <- compute_kept_years(km_data)

  kept_years <- axis_info$kept_years
  max_year   <- axis_info$max_year

  # -----------------------------------
  # log-rank on discretized time
  # -----------------------------------
  logrank <- survdiff(
    Surv(time_fit, event) ~ group,
    data = km_data
  )

  pval <- 1 - pchisq(
    logrank$chisq,
    length(logrank$n) - 1
  )

  # -----------------------------------
  # survival fit
  # -----------------------------------
  fit <- survfit(
    Surv(time_fit, event) ~ group,
    data = km_data
  )

  # -----------------------------------
  # palette
  # -----------------------------------
  n_groups <- length(unique(km_data$group))
  palette  <- IBM_palette[1:n_groups]

  # -----------------------------------
  # KM plot
  # -----------------------------------
  km_plot <- ggsurvplot(

    fit,
    data = km_data,

    size = 1.5,

    conf.int = FALSE,

    pval = FALSE,

    risk.table = TRUE,
    risk.table.col = "strata",
    risk.table.title = "",
    tables.y.text = FALSE,
    tables.y.text.col = FALSE,

    censor.shape = 124,
    censor.size = 3,

    legend.title = "",

    xlab = "Time (years)",
    ylab = "Overall survival probability",

    break.x.by = 1,

    xlim = c(0, max_year),

    palette = palette,

    ggtheme = theme_bw(base_size = 18)
  )

  # -----------------------------------
  # main plot styling
  # -----------------------------------
  main_plot <- km_plot$plot +

    coord_cartesian(
      xlim = c(0, max_year)
    ) +

    scale_x_continuous(
      breaks = seq(0, max_year, by = 1)
    ) +

    annotate(
      "text",
      x     = max_year * 0.98,
      y     = 0.08,
      label = paste0("Log-rank p = ", signif(pval, 3)),
      hjust = 1,
      size  = 6
    ) +

    ggtitle(title_text) +

    theme(
      legend.position = "bottom",
      legend.text = element_text(size = 14),
      plot.title = element_text(face = "bold", hjust = 0.5),
      panel.grid.major = element_line(colour = "#d9d9d9", linewidth = 0.4),
      panel.grid.minor = element_blank(),
      panel.border = element_blank()
    )

  # -----------------------------------
  # custom risk table: drop default text
  # layer and replace with filtered labels
  # -----------------------------------
  rt_layers  <- km_plot$table$layers
  rt_is_text <- sapply(
    rt_layers,
    function(x) inherits(x$geom, "GeomText")
  )
  km_plot$table$layers <- rt_layers[!rt_is_text]

  rt_data <- km_plot$table$data

  risk_table <- km_plot$table +

    geom_text(
      data = rt_data %>%
        filter(time %in% kept_years) %>%
        mutate(
          label = ifelse(
            n.risk < 10,
            "",
            as.character(n.risk)
          )
        ),
      aes(
        x = time,
        y = strata,
        label = label,
        colour = strata
      ),
      size = 5,
      show.legend = FALSE
    ) +

    scale_x_continuous(
      breaks = kept_years,
      limits = c(0, max_year)
    ) +

    theme_bw(base_size = 16) +

    theme(
      axis.title.y = element_blank(),
      axis.text.y  = element_blank(),
      axis.ticks.y = element_blank(),
      panel.grid   = element_blank(),
      panel.border = element_blank()
    )

  # -----------------------------------
  # combine
  # -----------------------------------
  combined_plot <- plot_grid(
    main_plot,
    risk_table,
    ncol = 1,
    align = "v",
    rel_heights = c(5, 1.5)
  )

  return(
    list(
      plot = combined_plot,
      fit  = fit,
      pval = pval
    )
  )
}

# =========================================================
# RESTRICTED HORIZON KM PLOT
# Time is discretized at a resolution appropriate for the
# horizon (monthly for <= 1 yr, quarterly for <= 3 yr, yearly
# otherwise) BEFORE administrative censoring is applied.
# Log-rank is computed on the same discretized time.
# =========================================================
create_restricted_km_plot <- function(
    km_data,
    horizon_years,
    min_at_risk = 10
) {

  # -----------------------------------
  # x-axis ticks: whole-year intervals
  # (0.5 yr steps for 1-year horizon)
  # regardless of discretization resolution
  # -----------------------------------
  if (horizon_years <= 1) {
    x_break <- 0.5      # 0, 0.5, 1
  } else {
    x_break <- 1        # whole years
  }

  # -----------------------------------
  # 1. discretize (same helper as full plot)
  # 2. administratively censor at horizon
  # -----------------------------------
  restricted_data <- km_data %>%
    mutate(
      time_fit = discretize_time(time, horizon_years = horizon_years),
      event    = if_else(time_fit > horizon_years, 0L, event),
      time_fit = pmin(time_fit, horizon_years)
    )
  # -----------------------------------
  # extend step function to horizon:
  # add one dummy censored row per group
  # at horizon_years so survfit draws the
  # flat tail all the way to the x limit.
  # these rows don't affect the log-rank
  # test which uses restricted_data below.
  # -----------------------------------
  dummy_rows <- restricted_data %>%
    distinct(group) %>%
    mutate(
      time_fit = horizon_years,
      event    = 0L
    )

  restricted_data_plot <- bind_rows(
    restricted_data,
    dummy_rows
  )

  # -----------------------------------
  # log-rank on discretized, censored time
  # (original data only, no dummy rows)
  # -----------------------------------
  logrank <- survdiff(
    Surv(time_fit, event) ~ group,
    data = restricted_data
  )

  pval <- 1 - pchisq(
    logrank$chisq,
    length(logrank$n) - 1
  )

  # -----------------------------------
  # survival fit
  # -----------------------------------
  fit <- survfit(
    Surv(time_fit, event) ~ group,
    data = restricted_data_plot
  )

  # -----------------------------------
  # dynamic y-axis zoom
  # only zoom in if the survival stays
  # above 0.5 for the full horizon —
  # otherwise show from 0 so curves
  # that drop below 0.5 aren't clipped
  # -----------------------------------
  y_min_raw <- floor(min(fit$surv, na.rm = TRUE) * 10) / 10
  y_min <- if_else(y_min_raw >= 0.5, y_min_raw, 0)

  # -----------------------------------
  # palette
  # -----------------------------------
  n_groups <- length(unique(restricted_data$group))
  palette  <- IBM_palette[1:n_groups]

  # -----------------------------------
  # KM plot
  # -----------------------------------
  km_plot <- ggsurvplot(

    fit,
    data = restricted_data_plot,

    size = 1.5,

    conf.int = FALSE,

    censor = FALSE,

    pval = FALSE,

    risk.table = TRUE,
    risk.table.col = "strata",
    risk.table.title = "",
    tables.y.text = FALSE,
    tables.y.text.col = FALSE,

    legend.title = "",
    legend = "bottom",

    xlab = "Time (years)",
    ylab = "Overall survival probability",

    break.x.by = x_break,

    xlim = c(0, horizon_years),

    palette = palette,

    ggtheme = theme_bw(base_size = 18)
  )

  # -----------------------------------
  # main plot styling
  # -----------------------------------
  main_plot <- km_plot$plot +

    coord_cartesian(
      xlim = c(0, horizon_years),
      ylim = c(y_min, 1)
    ) +

    annotate(
      "text",
      x     = horizon_years * 0.98,
      y     = y_min + (1 - y_min) * 0.08,
      label = paste0("Log-rank p = ", signif(pval, 3)),
      hjust = 1,
      size  = 6
    ) +

    ggtitle(
      paste0(horizon_years, "-year restricted survival")
    ) +

    theme(
      legend.position = "bottom",
      legend.text = element_text(size = 14),
      plot.title = element_text(face = "bold", hjust = 0.5),
      panel.grid.major = element_line(colour = "#d9d9d9", linewidth = 0.4),
      panel.grid.minor = element_blank(),
      panel.border = element_blank()
    )

  # -----------------------------------
  # risk table: suppress cells below
  # min_at_risk (same privacy rule as full plot)
  # -----------------------------------
  rt_layers  <- km_plot$table$layers
  rt_is_text <- sapply(
    rt_layers,
    function(x) inherits(x$geom, "GeomText")
  )
  km_plot$table$layers <- rt_layers[!rt_is_text]

  rt_data <- km_plot$table$data

  risk_table <- km_plot$table +

    geom_text(
      data = rt_data %>%
        mutate(
          label = ifelse(
            n.risk < min_at_risk,
            "",
            as.character(n.risk)
          )
        ),
      aes(
        x = time,
        y = strata,
        label = label,
        colour = strata
      ),
      size = 5,
      show.legend = FALSE
    ) +

    scale_x_continuous(
      breaks = seq(0, horizon_years, by = x_break),
      limits = c(0, horizon_years)
    ) +

    theme_bw(base_size = 16) +

    theme(
      legend.position = "none",
      axis.title.y = element_blank(),
      axis.text.y  = element_blank(),
      axis.ticks.y = element_blank(),
      panel.grid   = element_blank(),
      panel.border = element_blank()
    )

  # -----------------------------------
  # combine — slightly more height for
  # risk table than original (was 0.9)
  # -----------------------------------
  combined_plot <- plot_grid(
    main_plot,
    risk_table,
    ncol = 1,
    align = "v",
    rel_heights = c(5, 1.5)
  )

  return(
    list(
      plot = combined_plot,
      fit  = fit,
      pval = pval
    )
  )
}

# =========================================================
# RUN HORIZON ANALYSIS
# Runs the full follow-up KM plot plus one restricted KM
# plot per horizon. Saves each plot as a PNG to output_dir
# and returns a named list with plots and p-values.
# =========================================================
run_horizon_analysis <- function(
    km_data,
    horizons   = c(1, 3, 5),
    output_dir = "outputs",
    width      = 12,
    height     = 8,
    dpi        = 300
) {

  # -----------------------------------
  # create output directory if needed
  # -----------------------------------
  if (!dir.exists(output_dir)) {
    dir.create(output_dir, recursive = TRUE)
  }

  results <- list()

  # -----------------------------------
  # full follow-up
  # -----------------------------------
  cat("\nFitting full follow-up KM...\n")

  full <- create_full_km_plot(
    km_data    = km_data,
    title_text = "Full follow-up"
  )

  ggsave(
    filename = file.path(output_dir, "km_full.png"),
    plot     = full$plot,
    width    = width,
    height   = height,
    dpi      = dpi
  )

  cat(
    "  Log-rank p =",
    signif(full$pval, 3),
    "\n"
  )

  results[["full"]] <- list(
    plot = full$plot,
    fit  = full$fit,
    pval = full$pval
  )

  # -----------------------------------
  # restricted horizons
  # -----------------------------------
  for (h in horizons) {

    cat(
      "\nFitting", h, "-year restricted KM...\n",
      sep = ""
    )

    restricted <- create_restricted_km_plot(
      km_data       = km_data,
      horizon_years = h
    )

    filename <- file.path(
      output_dir,
      paste0("km_", h, "yr.png")
    )

    ggsave(
      filename = filename,
      plot     = restricted$plot,
      width    = width,
      height   = height,
      dpi      = dpi
    )

    cat(
      "  Log-rank p =",
      signif(restricted$pval, 3),
      "\n"
    )

    key <- paste0(h, "yr")

    results[[key]] <- list(
      plot = restricted$plot,
      fit  = restricted$fit,
      pval = restricted$pval
    )
  }

  # -----------------------------------
  # summary table of p-values
  # -----------------------------------
  pval_summary <- tibble(
    analysis = names(results),
    pval     = map_dbl(results, ~ .x$pval)
  )

  cat("\n====================================\n")
  cat("P-VALUE SUMMARY\n")
  cat("====================================\n")
  print(pval_summary)

  results[["pval_summary"]] <- pval_summary

  return(results)
}
