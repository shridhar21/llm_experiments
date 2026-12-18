#!/usr/bin/env bash
set -euo pipefail
# From project root. Pass sbatch options such as --account and --partition.
source hpc/sharanga.sh
dep=()
for m in llama gemma qwen smol phi; do
  for pass in ${PASSES:-validate}; do
    job=$(sbatch --parsable -A "$HPC_ACCOUNT" -p "$GPU_PARTITION" --qos="$HPC_QOS" --nodes=1 --mem=32G --time="${JOB_TIME:-02:00:00}" "${dep[@]}" hpc/job.sh "$pass" "$m")
    echo "$m $pass $job"
    dep=(--dependency="afterok:${job%%;*}")
  done
done
