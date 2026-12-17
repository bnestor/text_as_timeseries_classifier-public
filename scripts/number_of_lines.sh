#!/bin/bash
#SBATCH -p <PARTITION>
#SBATCH -c 12 #number of cpus
#SBATCH --time=06-02:00:00 # the maximum time to run a file
#SBATCH --output slurm-ft-%j.out
#SBATCH --error slurm-ft-%j.out
#SBATCH --mem=1M # gb f ram
#SBATCH --gres=gpu:1 # add a gpu


source .venv/bin/activate


# export environment variables
export $(cat .env | xargs)

PROJECT_DIR=/path/to/user/dir


# optional parquet to folder
# python -u -c "from src.utils import convert_parquet_to_text; convert_parquet_to_text('/path/to/user/dir/synthetic_time_series/data/data/train/*.parquet')"
# python -u -c "from src.utils import convert_parquet_to_text; convert_parquet_to_text('/path/to/user/dir/synthetic_time_series/data/data/tuning/*.parquet')"
# python -u -c "from src.utils import convert_parquet_to_text; convert_parquet_to_text('/path/to/user/dir/synthetic_time_series/data/data/held_out/*.parquet')"

# Number of lines 
python -u src/hp_tune_classifier.py data.train_data_path="${PROJECT_DIR}/synthetic_time_series/data/data/train/text/*.txt" \
    data.validation_data_path="${PROJECT_DIR}/synthetic_time_series/data/data/tuning/text/*.txt" \
    data.test_data_path="${PROJECT_DIR}/synthetic_time_series/data/data/held_out/text/*.txt" \
    training.test=true \
    training.batch_size=64 \
    training.early_stopping_patience=10 \
    training.num_workers=0 \
    training.precision=32 \
    training.learning_rate=1e-5 \
    training.epsilon=null\
    model.max_sequence_length=1024 \
    task.setting="continuous" \
    task.name="n_lines" \
    task.output_dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/real" \
    task.input_data.cutoff="at_first_event" \
    'task.input_data.cutoff_arg="MEDICATION//LINE_NUMBER"' \
    task.inclusion_criteria.min_num_events=1 \
    'task.inclusion_criteria.has_event=["MEDICATION//LINE_NUMBER"]' \
    task.task_config.code="number_of_lines" \
    task.task_config.exclude_columns=null \
    'task.task_config.operation="df.filter(pl.col(\"code\").eq(\"MEDICATION//LINE_NUMBER\")).select(pl.col(\"numeric_value\").cast(pl.Float64,strict=False)).max()>2"'

echo "Train no privacy"
python -u src/classifier.py --config-dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/real/" \
    --config-name="best_config.yaml"\
    task.output_dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/real/best_model/" \
    training.test=false \
    '+model.name=null'

echo "Test no privacy"
python -u src/classifier.py --config-dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/real/" \
    --config-name="best_config.yaml"\
    task.output_dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/real/best_model/" \
    training.test=true \
    '+model.name=null'

echo "LiRA no privacy"
python -u src/LiRA.py --config-dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/real/" \
    --config-name="best_config.yaml" \
    task.output_dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/real/best_model/"  \
    training.test=false \
    +lira.num_shadow_models=512 \
    +lira.num_canaries=50


# # with dp

EPSILON=300
python -u src/hp_tune_classifier.py data.train_data_path="${PROJECT_DIR}/synthetic_time_series/data/data/train/text/*.txt" \
    data.validation_data_path="${PROJECT_DIR}/synthetic_time_series/data/data/tuning/text/*.txt" \
    data.test_data_path="${PROJECT_DIR}/synthetic_time_series/data/data/held_out/text/*.txt" \
    training.test=true \
    training.batch_size=64 \
    training.early_stopping_patience=10 \
    training.num_workers=0 \
    training.precision=32 \
    training.learning_rate=1e-5 \
    training.epsilon=$EPSILON \
    model.max_sequence_length=1024 \
    task.setting="continuous" \
    task.name="n_lines" \
    task.output_dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/epsilon_${EPSILON}/" \
    task.input_data.cutoff="at_first_event" \
    'task.input_data.cutoff_arg="MEDICATION//LINE_NUMBER"' \
    task.inclusion_criteria.min_num_events=1 \
    'task.inclusion_criteria.has_event=["MEDICATION//LINE_NUMBER"]' \
    task.task_config.code="number_of_lines" \
    task.task_config.exclude_columns=null \
    'task.task_config.operation="df.filter(pl.col(\"code\").eq(\"MEDICATION//LINE_NUMBER\")).select(pl.col(\"numeric_value\").cast(pl.Float64,strict=False)).max()>2"' \
    +optuna.search_space.max_epochs.type=int \
    +optuna.search_space.max_epochs.low=1 \
    +optuna.search_space.max_epochs.high=200


echo "Train epsilon ${EPSILON}"
python -u src/classifier.py --config-dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/epsilon_${EPSILON}/" \
    --config-name="best_config.yaml"\
    task.output_dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/epsilon_${EPSILON}/best_model/" \
    training.test=false

echo "Test epsilon ${EPSILON}"
python -u src/classifier.py --config-dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/epsilon_${EPSILON}/" \
    --config-name="best_config.yaml"\
    task.output_dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/epsilon_${EPSILON}/best_model/" \
    training.test=true

echo "LiRA epsilon ${EPSILON}"
python -u src/LiRA.py --config-dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/epsilon_${EPSILON}/" \
    --config-name="best_config.yaml" \
    task.output_dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/epsilon_${EPSILON}/best_model/"  \
    training.test=false \
    +lira.num_shadow_models=512 \
    +lira.num_canaries=50
    


# synthetic data

TEMP=0.9
python -u src/hp_tune_classifier.py data.train_data_path="${PROJECT_DIR}/synthetic_time_series/data/synthetic_generation/${TEMP}/text/*.txt" \
    data.validation_data_path="${PROJECT_DIR}/synthetic_time_series/data/synthetic_generation/tuning_${TEMP}/text/*.txt" \
    data.test_data_path="${PROJECT_DIR}/synthetic_time_series/data/data/held_out/text/*.txt" \
    training.test=false \
    training.batch_size=128 \
    training.early_stopping_patience=10 \
    training.num_workers=5 \
    training.precision=32 \
    training.learning_rate=1e-1 \
    training.max_epochs=100 \
    training.epsilon=null \
    model.max_sequence_length=1024 \
    task.setting="continuous" \
    task.name="n_lines" \
    task.output_dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/synthetic_t${TEMP}/" \
    task.input_data.cutoff="at_first_event" \
    'task.input_data.cutoff_arg="MEDICATION//LINE_NUMBER"' \
    task.inclusion_criteria.min_num_events=1 \
    'task.inclusion_criteria.has_event=["MEDICATION//LINE_NUMBER"]' \
    task.task_config.code="number_of_lines" \
    task.task_config.exclude_columns=null \
    'task.task_config.operation="df.filter((pl.col(\"code\").eq(\"MEDICATION//LINE_NUMBER\"))&pl.Series(df.select(pl.col(\"time\").le(pl.lit(df.filter(pl.col(\"code\").str.contains(\"MEDS_DEATH\")).select(\"time\").to_series().first()).fill_null(\"3000-01-01T00:00:00.000000\").str.to_datetime())))).select(pl.col(\"numeric_value\").cast(pl.Float64,strict=False)).max()>2"' ;

echo "Train synthetic 0.9"
python -u src/classifier.py --config-dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/synthetic_t${TEMP}/" \
    --config-name="best_config.yaml" \
    task.output_dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/synthetic_t${TEMP}/best_model/"  \
    training.test=false

echo "Test synthetic 0.9"
python -u src/classifier.py --config-dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/synthetic_t${TEMP}/" \
    --config-name="best_config.yaml" \
    task.output_dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/synthetic_t${TEMP}/best_model/"  \
    training.test=true

echo "LiRA synthetic ${TEMP}"
python -u src/make_prop_score.py  --config-dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/synthetic_t${TEMP}/" \
    --config-name="best_config.yaml" \
    task.output_dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/synthetic_t${TEMP}/best_model/"  \
    +data.real_data_path="${PROJECT_DIR}/synthetic_time_series/data/data/train/text/*.txt"

python -u src/tmp.py --config-dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/synthetic_t${TEMP}/" \
    --config-name="best_config.yaml" \
    task.output_dir="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/synthetic_t${TEMP}/best_model/"  \
    training.test=false \
    +lira.num_shadow_models=128 \
    +lira.num_canaries=225 \
    +lira.propensity="${PROJECT_DIR}/synthetic_time_series/data/nlines_results/synthetic_t${TEMP}/best_model/sample_props.json" \
    +model.name=null