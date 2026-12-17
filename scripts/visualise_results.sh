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



python -u src/privacy_audits.py '/path/to/user/dir/synthetic_time_series/data/data/train/text/*.txt' '/path/to/user/dir/synthetic_time_series/data/synthetic_generation/' /path/to/user/dir/synthetic_time_series/data/summary_statistics/

python -u src/visualise_results.py ../synthetic_time_series/data/
