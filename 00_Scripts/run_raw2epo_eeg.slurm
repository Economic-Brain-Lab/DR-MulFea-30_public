#! /bin/bash -l
#SBATCH --job-name=raw2epo_DR-MulFea-30
#SBATCH --array=0-32
#SBATCH --output=../05_Logs/raw2epo_%A_%a.out
#SBATCH --error=../05_Logs/raw2epo_%A_%a.out
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G

ml -q mamba
conda activate DR-MulFea-30

echo 'START'
srun python raw2epo_eeg.py $SLURM_ARRAY_TASK_ID
# move data from TMPDIR to RDM
# rsync -avuz  --progress $TMPDIR/ /QRISdata/Q3911/DR-MulFea-26/ 
echo 'DONE'