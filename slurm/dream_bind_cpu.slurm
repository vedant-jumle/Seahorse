#!/bin/bash
#SBATCH --job-name=db_analyze
#SBATCH --partition=compute-p1
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=3G
#SBATCH --output=/scratch/%u/logs/db_analyze_%j.out
#SBATCH --error=/scratch/%u/logs/db_analyze_%j.err

# dream_bind CPU job (no GPU): run.py --stage analyze on the saved answers, judge labels and panel labels.
#   MODEL=qwen25_15b OUT=/scratch/$USER/seahorse_runs/<run>/qwen25_15b sbatch slurm/dream_bind_cpu.slurm
set -eo pipefail

#   OUTS: several model dirs (space-separated) instead of OUT (addendum 7: base, _refusal, _pool dirs)
MODEL=${MODEL:?set MODEL}
OUTS=${OUTS:-${OUT:?set OUT or OUTS}}
REPO=${REPO:-/scratch/$USER/Seahorse}

if [ -n "${ENV_SH:-}" ]; then   # another cluster (slurm/daic_env.sh)
  source "$ENV_SH"
else
  module load 2025
  module load miniconda3
  eval "$(conda shell.bash hook)"
  conda activate seahorse
  export HF_HOME=/scratch/$USER/hf_cache
  export HF_HUB_OFFLINE=1
fi
export PYTHONUNBUFFERED=1
cd "$REPO"
echo "dream_bind analyze MODEL=$MODEL OUTS=$OUTS commit=$(git log -1 --oneline) node=$(hostname) job=$SLURM_JOB_ID"
# pytest (the whole dream_bind file, slow tests included) and every analyze call in ONE Python process
# (experiments/dream_bind/multi.py; see slurm/dream_bind.slurm)
SPECS=""
for OUT in $OUTS; do SPECS="$SPECS;analyze|$OUT|"; done
export SPECS
python experiments/dream_bind/multi.py --model "$MODEL" --device cpu --pytest "-q tests/test_dream_bind.py"
