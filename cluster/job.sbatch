#!/bin/bash
# SLURM job for PARAM Ganga (2x V100). Test: sbatch --export=ALL,HK_MODE=check -t 00:30:00 job.sbatch
# Real run: sbatch job.sbatch -- resubmits itself before the 24 h limit until done.
#SBATCH -J hipkb
#SBATCH -A iitr
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH -t 24:00:00
#SBATCH -o /scratch/%u/hipkerbench/logs/job-%j.out

set -uo pipefail
source "/scratch/$USER/hipkerbench/repo/cluster/common.sh"

MODE="${HK_MODE:-full}"
ROUND="${HK_ROUND:-1}"
MAX_ROUNDS=6

# GPU nodes have no internet: use only what setup.sh downloaded.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-8}"

echo "job $SLURM_JOB_ID  mode=$MODE  round=$ROUND  node=$(hostname)  $(date)"
echo "singularity: $SING"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

if [ "$MODE" = "check" ]; then
    in_container --nv python run_all.py --check || exit 1
    echo; echo "--- HIP kernel compile + run on the V100 ---"
    in_container --nv python scripts/smoke_test.py || exit 1
    echo; echo "--- 4-bit quantisation (bitsandbytes) on the V100 ---"
    in_container --nv python -c "
import torch, bitsandbytes as bnb
layer = bnb.nn.Linear4bit(256, 256, compute_dtype=torch.float16).cuda()
out = layer(torch.randn(4, 256, device='cuda', dtype=torch.float16))
print('bitsandbytes ok', tuple(out.shape))" || exit 1
    echo; echo "CHECK PASSED -- submit the real run:"
    echo "  sbatch $REPO/cluster/job.sbatch"
    exit 0
fi

in_container --nv python run_all.py --hours 23
rc=$?

if [ $rc -eq 2 ] && [ "$ROUND" -lt "$MAX_ROUNDS" ]; then
    echo "not finished -- submitting round $((ROUND + 1))"
    sbatch --export=ALL,HK_MODE=full,HK_ROUND=$((ROUND + 1)) "$REPO/cluster/job.sbatch"
elif [ $rc -eq 0 ]; then
    echo "DONE. Report: $DATA/report.txt"
fi
exit $rc
