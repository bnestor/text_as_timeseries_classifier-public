#!/bin/bash
#SBATCH -p <PARTITION>
#SBATCH -c 12 #number of cpus
#SBATCH --time=06-02:00:00 # the maximum time to run a file
#SBATCH --output slurm-ft-%j.out
#SBATCH --error slurm-ft-%j.out
#SBATCH --mem=1M # gb f ram
#SBATCH --gres=gpu:1 # add a gpu

source .venv/bin/activate

python -m unittest tests/testLiRA.py