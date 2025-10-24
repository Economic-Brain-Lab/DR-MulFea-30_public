#! /bin/bash -l
#SBATCH --job-name=csd2tun_perCue_DR-MulFea-30
#SBATCH --array=0-31
#SBATCH --output=../05_Logs/csd2tun_perCue_%A_%a.out
#SBATCH --error=../05_Logs/csd2tun_perCue_%A_%a.out
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G

ml -q mamba
conda activate DR-MulFea-30

echo 'START'
srun python csd2tun.py $SLURM_ARRAY_TASK_ID
# move data from TMPDIR to RDM
# rsync -avuz  --progress $TMPDIR/ /QRISdata/Q3911/DR-MulFea-26/ 
echo 'DONE'