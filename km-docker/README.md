# KM-plot for Survival Analysis — Docker Setup

---

## 1. Install Docker

- **Mac**: https://docs.docker.com/desktop/install/mac-install/
- **Windows**: https://docs.docker.com/desktop/install/windows-install/
- **Linux**: https://docs.docker.com/engine/install/

---

## 2. Build the image

Do this once. It downloads R and installs all packages (~5 min).

```bash
docker build -t km-analysis .
```

---

## 3. Run the analysis

```bash
docker run --rm \
  -v /path/to/your/data:/data \
  -v /path/to/your/outputs:/outputs \
  km-analysis \
  --cohort /data/real "Real" false \
  --cohort /data/synthetic "Synthetic (temp = 0.9)" false \
  --index MEDICATION \
  --death MEDS_DEATH \
  --horizons 1,3,5 \
  --output /outputs
```

Replace:
- `/path/to/your/data` — folder containing the data
- `/path/to/your/outputs` — folder on your machine where the plots will be saved
- `--cohort` — one per group: path inside the container, display label, and whether synthetic (`true`/`false`)


---

## Options

| Flag | Description | Default |
|------|-------------|---------|
| `--cohort <path> <label> <synthetic>` | Path to real or synthetic data | required |
| `--index <pattern>` | Event code pattern for index date | `MEDICATION` |
| `--death <pattern>` | Event code pattern for death | `MEDS_DEATH` |
| `--horizons <n,n,n>` | Restricted survival horizons in years | `1,3,5` |
| `--output <path>` | Output directory inside the container | `/outputs` |

---

## Output files

| File | Description |
|------|-------------|
| `km_full.png` | Full follow-up Kaplan–Meier plot |
| `km_1yr.png` | 1-year restricted survival |
| `km_3yr.png` | 3-year restricted survival |
| `km_5yr.png` | 5-year restricted survival |

---

## Example with real + synthetic data

```bash
docker run --rm \
  -v ~/my_study/patients/data \
  -v ~/my_study/results/outputs \
  km-analysis \
  --cohort /data/real    "Real patients"  false \
  --cohort /data/synthetic "Synthetic (temp = 0.1)"    true \
  --index "ICU_ADMISSION_DATE" \
  --horizons 1,3,5
```

---

You can add multiple `--cohort` arguments if you want to add more temperatures to the plot. The `index` argument should also be changed depending on the name of the column in your dataset that we will measure survival time starting from

## Troubleshooting

**"at least two cohorts required"** — you need at least two `--cohort` arguments for a survival comparison between real and synthetic data

# If you already have R installed

You can also run it by modifying and then running the `run_km.sh` script to include the paths to your real/synthetic data 

Note that if you choose this path, you also have to modify the `run_analysis.R` script and the relative path to the source at the top of the script. Rather than the path pointing to the app:

```r

source("/app/R/km_functions.R")

```

You can modify to start from the `R` folder:

```r

source("R/km_functions.R")

```