# text-as-timeseries-classifier

This repository classifies timeseries that are converted to MEDS format and represented entirely in text space. For example:

```
SEX: F SITE: 2
<csv> timestamp, code, numeric_value,
1960-12-25, BIRTH,, 
2027-01-01 12:00:00, BP diastolic (mmHg), 120,
2027-01-01 12:00:00, BP systolic (mmHg), 90,
2027-01-01 13:00:00, BP diastolic (mmHg), 119,
2027-01-01 13:00:00, BP systolic (mmHg), 85,
```


## Installation

Linux and Max:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e '.[dev]' # install your code as an editable package
pre-commit install
```

Windows:
```bash
python3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -e '.[dev]'
.venv\Scripts\pre-commit install
```

## Usage

- Step 1: Organize text files into train/validation/testing. Fields: `data.training_data_path=<glob of your training textfiles> data.validation_data_path=<glob of your validation textfiles> data.test_data_path=<glob of your test textfiles>`
- Step 2: Configure the task input data (i.e. does it only use static data, does it cutoff at first event?). Fields: `task.input_data.cutoff=<your setting> task.input_data.cutoff_arg=<your setting>`
- Step 3: define the executable polars extraction to obtain the label. Fields: `task.task_config.code=<the name of your new label> task.task_config.exclude_columns=<list or string of columns to exclude> task.task_config.operation=<the polars expression to obtain the label on a df>`
- Step 4: Define the inclusion criteria. Fields: `task.inclusion_criteria.min_num_events=<number of required events> task.inclusion_criteria.has_event=<subset to sequences that have this code>`
- Step 5: Train a model. `python -u src/classifier.py training.test=false <your custom args> `
- Step 6: Test a model. `python -u src/classifier.py training.test=true <your custom args> `

### Example
i.e. Estimate how long an animal is observed for in MoveBank.
```bash
python -u src/classifier.py data.train_data_path="data/movebank_cc/train/*.txt" \
    data.validation_data_path="data/movebank_cc/val/*.txt" \
    data.test_data_path="data/movebank_cc/val/*.txt" \
    training.test=false \
    training.batch_size=4 \
    training.early_stopping_patience=10 \
    training.num_workers=4 \
    training.precision=32 \
    training.learning_rate=1e-5 \
    task.setting="continuous" \
    task.name="observation_time" \
    task.output_dir="outputs/movebank_observation_time_classifier" \
    task.input_data.cutoff="at_first_event" \
    task.input_data.cutoff_arg="location-long" \
    task.inclusion_criteria.min_num_events=1 \
    task.inclusion_criteria.has_event="location-lon" \
    task.task_config.code="location-lon" \
    task.task_config.exclude_columns=null \
    'task.task_config.operation="df.select((pl.col(\"timestamp\").max() - pl.col(\"timestamp\").min()).dt.total_seconds() / 3600 / 24)"'
```

## REB number
H25-01477 Expiring 2026-09-24 (PRISm)



## Usage
```bash
sbatch scripts/median_survival.sh
sbatch scripts/number_of_lines.sh
sbatch scripts/recist.sh

sbatch scripts/visualise_results.sh
```



## License
GNU GENERAL PUBLIC LICENSE 3.0

## Project status
If you have run out of energy or time for your project, put a note at the top of the README saying that development has slowed down or stopped completely. Someone may choose to fork your project or volunteer to step in as a maintainer or owner, allowing your project to keep going. You can also make an explicit request for maintainers.

## Citation
```bash
Check back later
```

