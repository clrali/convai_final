#!/usr/bin/env bash
set -euo pipefail

prev_job=""

for stage in data pilot baselines_dev wsp adapt freeze test side; do
    dependency=()

    if [[ -n "$prev_job" ]]; then
        dependency=(--dependency=afterok:"$prev_job")
    fi

    job_id=$(sbatch --parsable \
        "${dependency[@]}" \
        --export=ALL,STAGE="$stage" \
        slurm/stage.sbatch)

    job_id="${job_id%%;*}"
    echo "Submitted $stage: Job $job_id"
    prev_job="$job_id"
done

# Run analysis after all previous stages finish successfully
sbatch \
    --dependency=afterok:"$prev_job" \
    --job-name=analyze \
    --output=analyze-%j.out \
    --error=analyze-%j.err \
    --wrap="STAGE=analyze bash scripts/run_all.sh"