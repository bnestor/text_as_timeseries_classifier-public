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
HUGGINGFACE_PATH=/path/to/huggingface_models

python -u src/hp_tune_classifier.py data.train_data_path="${PROJECT_DIR}/synthetic_time_series/data/MEDS_RY_data/data/train/text/*.txt" \
    data.validation_data_path="${PROJECT_DIR}/synthetic_time_series/data/MEDS_RY_data/data/tuning/text/*.txt" \
    data.test_data_path="${PROJECT_DIR}/synthetic_time_series/data/MEDS_RY_data/data/held_out/text/*.txt" \
    training.test=false \
    training.batch_size=64 \
    training.early_stopping_patience=10 \
    training.num_workers=11 \
    training.precision=32 \
    training.learning_rate=1e-5 \
    training.epsilon=null\
    model.max_sequence_length=2048 \
    task.setting="continuous" \
    task.name="readmission" \
    task.output_dir="${PROJECT_DIR}/synthetic_time_series/data/MIMIC_readmission/real_long/" \
    task.input_data.cutoff="at_first_event" \
    'task.input_data.cutoff_arg="HOSPITAL_DISCHARGE//"' \
    task.inclusion_criteria.min_num_events=1 \
    'task.inclusion_criteria.has_event=["ICU_DISCHARGE//"]' \
    task.task_config.code="readmission" \
    task.task_config.exclude_columns=[] \
    'task.task_config.operation=null' \
    optuna.n_trials=10 \
    model.name=$HUGGINGFACE_PATH/thomas-sounack/BioClinical-ModernBERT-large \


echo "Train no privacy"
    python -u src/classifier.py --config-dir="${PROJECT_DIR}/synthetic_time_series/data/MIMIC_readmission/real/" \
        --config-name="best_config.yaml"\
        task.output_dir="${PROJECT_DIR}/synthetic_time_series/data/MIMIC_readmission/real/best_model/"  \
        training.test=false
    
echo "Test no privacy"
    python -u src/classifier.py --config-dir="${PROJECT_DIR}/synthetic_time_series/data/MIMIC_readmission/real/" \
        --config-name="best_config.yaml"\
        task.output_dir="${PROJECT_DIR}/synthetic_time_series/data/MIMIC_readmission/real/best_model/"  \
        training.test=true

