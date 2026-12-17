FROM rocker/tidyverse:4.3.1

# ── system libraries needed by survminer/ggplot2 ─────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    libcurl4-openssl-dev \
    libssl-dev \
    libxml2-dev \
    libfontconfig1-dev \
    libfreetype6-dev \
    libharfbuzz-dev \
    libfribidi-dev \
    libpng-dev \
    libtiff5-dev \
    libjpeg-dev \
    && rm -rf /var/lib/apt/lists/*

# ── R packages ────────────────────────────────────────────────────────────────
# Use a fixed CRAN snapshot for reproducibility
RUN Rscript -e "\
  options(repos = c(CRAN = 'https://packagemanager.posit.co/cran/2024-01-01')); \
  install.packages(c( \
    'survival', \
    'survminer', \
    'cowplot', \
    'tidyverse' \
  ), dependencies = TRUE)"

# ── copy analysis code ────────────────────────────────────────────────────────
WORKDIR /app
COPY R/ R/

# ── output directory (override with -v /host/path:/outputs) ──────────────────
RUN mkdir -p /outputs

ENTRYPOINT ["Rscript", "/app/R/run_analysis.R"]
CMD ["--help"]
