# Libraries
library(survival)
library(tidyverse)
library(tibble)
library(survminer)
library(cowplot)
library(tidyverse)

file_path = "C:\\Users\\<you_username>\\synthetic-data-archive\\data\\data\\train\\text"

# folder containing txt files
files <- list.files(
 file_path,
  pattern = "\\.txt$",
  full.names = TRUE
)

# read all files
df <- tibble(
  file = basename(files),
  text = map_chr(files, readr::read_file)
)


# Synthetic data
file_path = "C:\\Users\\<you_username>\\synthetic-data-archive\\data\\synthetic_generation\\tuning_0.9\\text"

# folder containing txt files
files <- list.files(
  file_path,
  pattern = "\\.txt$",
  full.names = TRUE
)

# read all files
df_syn <- tibble(
  file = basename(files),
  text = map_chr(files, readr::read_file)
)


# Print dataframe
all_events <- df %>%

  mutate(

    # keep only event section
    event_text = str_extract(
      text,
      "(?s)(?<=<event>).*?(?=</event>)"
    )

  ) %>%

  mutate(

    # split into lines
    lines = str_split(event_text, "\n")

  ) %>%

  unnest(lines) %>%

  filter(lines != "") %>%

  separate(
    lines,
    into = c("time", "code", "numeric_value"),
    sep = ",",
    fill = "right"
  )

print(all_events)

all_events <- all_events %>%
 filter(time != "time")

all_events <- all_events %>%
  mutate(time_date = as.Date(time))

########## Synthetic data #################


all_events_syn <- df_syn %>%

  mutate(

    # remove synthetic-only tags
    text = str_replace_all(text, "<static>", ""),

    text = str_replace_all(text, "</static>", ""),

    # extract event section
    event_data = str_split_fixed(
      text,
      "<event>",
      2
    )[,2]

  ) %>%

  # split each patient into lines
  mutate(
    lines = str_split(event_data, "\n")
  ) %>%

  # one row per event
  unnest(lines) %>%

  # remove blanks + CSV header
  filter(
    lines != "",
    lines != "time,code,numeric_value"
  ) %>%

  # split CSV columns
  separate(
    lines,
    into = c(
      "time",
      "code",
      "numeric_value"
    ),
    sep = ",",
    fill = "right"
  )

print(all_events_syn)
######## Real patients ############
death_times <- all_events %>%

  mutate(
    time_date = as.Date(time)
  ) %>%

  group_by(file) %>%

  summarise(

    diagnosis_date = min(
      time_date[str_detect(code, "MEDICATION")],
      na.rm = TRUE
    ),

    death_date = min(
      time_date[str_detect(code, "MEDS_DEATH")],
      na.rm = TRUE
    ),

    last_followup_date = max(time_date, na.rm = TRUE),

    final_date = if_else(
      is.infinite(death_date),
      last_followup_date,
      death_date
    )

  )

death_times_syn <- all_events_syn %>%

  mutate(
    time_date = as.Date(substr(time, 1, 10))
  ) %>%

  group_by(file) %>%

  # get patient birth date
  mutate(

    birth_date = min(
      time_date[str_detect(code, "MEDS_BIRTH")],
      na.rm = TRUE
    )

  ) %>%

  # remove events before birth
  filter(
    time_date >= birth_date
  ) %>%

  summarise(

    diagnosis_date = min(
      time_date[str_detect(code, "MEDICATION")],
      na.rm = TRUE
    ),

    death_date = min(
      time_date[str_detect(code, "MEDS_DEATH")],
      na.rm = TRUE
    ),

    last_followup_date = max(time_date, na.rm = TRUE),

    final_date = dplyr::if_else(
      is.infinite(death_date),
      last_followup_date,
      death_date
    )

  )
death_times <- death_times %>%
  mutate(time = as.numeric(final_date-diagnosis_date)) %>%
  mutate(event = if_else(is.infinite(death_date), 0, 1)) %>%
  mutate(group = "Real")


death_times_syn <- death_times_syn %>%
  mutate(time = as.numeric(final_date-diagnosis_date)) %>%
  mutate(event = if_else(is.infinite(death_date), 0, 1)) %>%
  mutate(group = "Synthetic (temperature = 0.9)")

km_dat <- dplyr::bind_rows(death_times, death_times_syn)





# -----------------------------------
# PREP — snap to year, count survivors
# -----------------------------------
km_dat <- dplyr::bind_rows(death_times, death_times_syn) %>%
  filter(time > 0) %>%
  mutate(
    time     = time / 365.25,
    time_yr  = floor(time)        # snap to year
  )

# for each group, count survivors at each integer year
all_years <- 0:floor(max(km_dat$time))
groups    <- unique(km_dat$group)

survivor_counts <- map_dfr(all_years, function(yr) {
  map_dfr(groups, function(grp) {
    n <- km_dat %>%
      filter(group == grp, time >= yr) %>%
      nrow()
    tibble(year = yr, group = grp, n_at_risk = n)
  })
})

# -----------------------------------
# FILTER — keep years where either group
# changes by >=10 from last kept year
# drop years where either group < 10
# -----------------------------------
keep_years_per_group <- function(counts, grp) {

  counts %>%
    filter(group == grp) %>%
    arrange(year) %>%
    filter(n_at_risk >= 10) %>%                        # drop < 10 survivors
    mutate(delta = abs(n_at_risk - lag(n_at_risk))) %>% # diff from previous row
    filter(is.na(delta) | delta >= 10) %>%              # keep first row + delta >= 10
    pull(year)
}

kept_per_group <- map(groups, ~ keep_years_per_group(survivor_counts, .x))

# union of kept years across groups
#kept_years <- sort(unique(unlist(kept_per_group)))
kept_years <- sort(Reduce(intersect, kept_per_group))

# truncate at last year where ANY group has >= 10 survivors
max_year <- survivor_counts %>%
  filter(n_at_risk >= 10) %>%
  pull(year) %>%
  max()

kept_years <- kept_years[kept_years <= max_year]

cat("Kept years:", kept_years, "\n")
cat("X-axis max:", max_year,   "\n")

# -----------------------------------
# FIT MODEL — on yearly-snapped time
# -----------------------------------
fit <- survfit(
  Surv(time_yr, event) ~ group,
  data = km_dat
)

# -----------------------------------
# KM OBJECT
# -----------------------------------
km_plot <- ggsurvplot(

  fit,
  data = km_dat,

  size           = 1.8,
  conf.int       = FALSE,           # cleaner for chunky step view
  pval           = TRUE,
  pval.size      = 7,

  risk.table        = TRUE,
  risk.table.col    = "strata",
  risk.table.title  = "",
  tables.y.text     = FALSE,
  tables.y.text.col = FALSE,

  legend.labs  = c("Real", "Synthetic (temp = 0.9)"),
  legend.title = "",

  censor.shape  = 124,
  censor.size   = 3,
  xlab          = "Time from on-treatment (years)",
  ylab          = "Overall survival probability",

  # x-axis ticks at kept years only
  break.x.by   = 1,
  xlim          = c(0, max_year),

  palette = c("#ffb000", "#648fff"),
  ggtheme = theme_bw(base_size = 20)
)

# -----------------------------------
# MAIN KM PLOT — x-axis at kept years
# -----------------------------------
main_plot <- km_plot$plot +

  scale_x_continuous(
    limits = c(0, max_year)
  ) +

  theme(
    legend.position  = "top",
    legend.text      = element_text(size = 16),
    axis.title       = element_text(face = "bold", size = 20),
    axis.text        = element_text(size = 16),
    panel.grid.major = element_line(colour = "#d9d9d9", linewidth = 0.5),
    panel.grid.minor = element_blank(),
    panel.border     = element_blank()
  )

# -----------------------------------
# RISK TABLE — kept years, suppress < 10
# -----------------------------------
rt_layers <- km_plot$table$layers
rt_is_text <- sapply(rt_layers, function(x) inherits(x$geom, "GeomText"))
km_plot$table$layers <- rt_layers[!rt_is_text]

rt_data <- km_plot$table$data

risk_table <- km_plot$table +

  geom_text(
    data = rt_data %>%
      filter(time %in% kept_years) %>%        # %>% stays inside data = ...
      mutate(label = ifelse(n.risk < 10, "", as.character(n.risk))),
    aes(x = time, y = strata, label = label, colour = strata),
    size        = 5,
    show.legend = FALSE
  ) +

  scale_x_continuous(
    breaks = kept_years,
    limits = c(0, max_year)
  ) +

  theme_bw(base_size = 16) +

  theme(
    axis.title.y  = element_blank(),
    axis.title.x  = element_text(face = "bold", size = 16),
    axis.text.x   = element_text(size = 14),
    axis.text.y   = element_blank(),
    axis.ticks.y  = element_blank(),
    panel.grid    = element_blank(),
    panel.border  = element_blank()
  )

# -----------------------------------
# COMBINE
# -----------------------------------
combined_plot <- plot_grid(
  main_plot,
  risk_table,
  ncol        = 1,
  align       = "v",
  rel_heights = c(5, 1.1)
)

# -----------------------------------
# SHOW / SAVE
# -----------------------------------
print(combined_plot)

ggsave(
  "km_plot_clean_kept_years.png",
  combined_plot,
  width  = 16,
  height = 11,
  dpi    = 600
)
