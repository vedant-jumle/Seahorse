#!/bin/bash
# dream_bind PREREG addendum 10 (bigger models). Per model: smoke -> stage 0, probe, text generation, collide
# add8 / add8pool / add9 (parallel) -> original judge + gpt-oss -> Gemma-4 -> analyze. All GPU jobs on gpu-a100:
# fp32 7-9B does not fit a 32 GB V100. From the repo on DelftBlue:
#   REPO=$PWD bash experiments/dream_bind/submit_add10.sh [RUN_ROOT]      # PARTS="qwen25_7b llama31_8b qwen35_9b"
# DAIC: ENV_SH, GPU_ARGS, CPU_ARGS, RUNS, LOGS, MAX_GB override the DelftBlue defaults (slurm/daic_env.sh).
set -euo pipefail

export REPO=${REPO:-$PWD}
cd "$REPO"
RUN=${1:-${RUNS:-/scratch/$USER/seahorse_runs}/dream_bind_add10_$(date +%Y%m%d_%H%M)}
PARTS=${PARTS:-qwen25_7b llama31_8b qwen35_9b}
mkdir -p "$RUN" "${LOGS:-/scratch/$USER/logs}"
A100=${GPU_ARGS:-"--partition=gpu-a100 --cpus-per-task=4 --mem-per-cpu=7900M --gpus-per-task=1"}
CPU=${CPU_ARGS:-"--partition=compute-p1 --cpus-per-task=2 --mem-per-cpu=3G"}
GPU=slurm/dream_bind.slurm
PANEL=slurm/dream_bind_panel.slurm
ANA=slurm/dream_bind_cpu.slurm

sub() {  # script, name, sbatch args..., then the env as the last argument
  local script=$1 name=$2; shift 2
  local env=${!#}
  sbatch --parsable --job-name="$name" "${@:1:$#-1}" --export="ALL,$env" "$script"
}

chain() {  # model, stage-0 stages, time factor (1 = full-attention 7-8B; 2 = hybrid 9B)
  local M=$1 S0=$2 F=$3 L="--max-reserved-gb ${MAX_GB:-75}" S=$RUN/smoke
  local sm s0 pr tx c1 c2 c3 j pa pb an
  sm=$(sub $GPU a10_${M}_smoke $A100 --time=0$((F+1)):00:00 "MODEL=$M,SPECS=$S0|$S/$M|--tiny $L;probe|$S/$M|--tiny --probe-set add8 $L;gen|$S/$M|--tiny --gen-set text $L;collide|$S/$M|--tiny --collide-set add8 $L;collide|$S/${M}_pp|--tiny --collide-set add8pool $L;collide|$S/${M}_g9|--tiny --collide-set add9 $L;analyze|$S/${M}_g9|")
  local d="--dependency=afterok:$sm --kill-on-invalid-dep=yes"
  s0=$(sub $GPU a10_${M}_stage0 $A100 $d --time=0$((F+1)):00:00 "MODEL=$M,STAGES=$S0,OUT=$RUN/$M")
  pr=$(sub $GPU a10_${M}_probe $A100 $d --time=0$((F+1)):00:00 "MODEL=$M,STAGES=probe,OUT=$RUN/$M,EXTRA=--probe-set add8")
  tx=$(sub $GPU a10_${M}_text $A100 $d --time=$((5*F)):00:00 "MODEL=$M,STAGES=gen,OUT=$RUN/$M,EXTRA=--gen-set text")
  c1=$(sub $GPU a10_${M}_collide $A100 $d --time=$((3*F)):00:00 "MODEL=$M,STAGES=collide,OUT=$RUN/$M,EXTRA=--collide-set add8")
  c2=$(sub $GPU a10_${M}_poolpairs $A100 $d --time=$((5*F)):00:00 "MODEL=$M,STAGES=collide,OUT=$RUN/${M}_pp,EXTRA=--collide-set add8pool")
  c3=$(sub $GPU a10_${M}_g9 $A100 $d --time=$((3*F)):00:00 "MODEL=$M,STAGES=collide,OUT=$RUN/${M}_g9,EXTRA=--collide-set add9")
  local dj="--dependency=afterok:$tx:$c1:$c2:$c3 --kill-on-invalid-dep=yes" MD="$M ${M}_collide ${M}_pp_collide ${M}_g9_collide"
  j=$(sub $GPU a10_${M}_judge $A100 $dj --time=06:00:00 "MODEL=$M,SPECS=judge|$RUN/$M|;judge|$RUN/${M}_pp|;judge|$RUN/${M}_g9|")
  pa=$(sub $PANEL a10_${M}_gptoss $A100 $dj --time=08:00:00 "RUN=$RUN,JUDGE=gptoss,MODELS=$MD")
  pb=$(sub $PANEL a10_${M}_gemma4 $A100 --dependency=afterok:$tx:$c1:$c2:$c3,afterany:$pa --kill-on-invalid-dep=yes --time=08:00:00 "RUN=$RUN,JUDGE=gemma4,MODELS=$MD")
  an=$(sub $ANA a10_${M}_analyze $CPU --dependency=afterok:$s0:$pr:$j:$pa:$pb --kill-on-invalid-dep=yes --time=02:00:00 "MODEL=$M,OUTS=$RUN/$M $RUN/${M}_pp $RUN/${M}_g9")
  echo "$M: smoke $sm -> stage0 $s0, probe $pr, text $tx, collide $c1, poolpairs $c2, g9 $c3 -> judge $j, gptoss $pa, gemma4 $pb -> analyze $an"
}

{
  echo "dream_bind addendum 10 run $RUN, parts '$PARTS', submitted $(date -Is) at commit $(git rev-parse HEAD)"
  for M in $PARTS; do
    case $M in
    qwen25_7b|llama31_8b) chain $M "patch knockout" 1 ;;
    qwen35_9b)            chain $M "patch" 2 ;;
    *) echo "unknown part $M"; exit 1 ;;
    esac
  done
} | tee -a "$RUN/jobs.txt"
