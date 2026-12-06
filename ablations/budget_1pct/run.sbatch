#!/bin/bash
# WSP at a 1% edit budget on OLMo-2 1B: the third point of the budget curve (0.01% / 0.1% / 1%).
# Needs the editor API key in the submitting shell (passed through by --export=ALL):
#   export OPENAI_API_KEY=...        # same key as the main WSP stage
#   sbatch ablations/budget_1pct/run.sbatch
# Everything is written under ablations/budget_1pct/ (WSPMOL_RUN_DIR), so the 1% edits never
# enter artifacts/edits, where 04_select_freeze.py would list them among the frozen attempts.
# Same settings as the main 1B attempts: gpt-6.1-sol, 25 probe batches, 80 steps, 2 attempts per rule.
#SBATCH -J wsp-mol-budget1pct
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the project directory}"
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "OPENAI_API_KEY is not set; export it before sbatch (the editor needs it)." >&2
  exit 1
fi
export WSPMOL_ENV="${WSPMOL_ENV:-$HOME/scratch/conda-envs/wspmol}"
PY="$WSPMOL_ENV/bin/python"
export PATH="$WSPMOL_ENV/bin:$PATH"
unset PYTHONHOME PYTHONPATH
export HF_HOME="$SLURM_SUBMIT_DIR/.hf_cache"
A=ablations/budget_1pct
export WSPMOL_RUN_DIR="$SLURM_SUBMIT_DIR/$A"
export WSPMOL_DATA_DIR="$SLURM_SUBMIT_DIR/data"
MODEL=allenai/OLMo-2-0425-1B-Instruct
BUDGET=0.01
BS="${BS:-32}"
AGENT="${AGENT_MODEL:-gpt-6.1-sol}"
API="${AGENT_API:-responses}"
ATTEMPTS="${ATTEMPTS:-0 1}"

"$PY" -c "import torch; torch.ones(1, device='cuda'); print('CUDA ok:', torch.cuda.get_device_name(0))"
for r in chlorine mass; do
  for att in $ATTEMPTS; do
    name="wsp_${r}_b${BUDGET}_a${att}"
    "$PY" scripts/03_wsp_edit.py --resume --model "$MODEL" --rule "$r" --budget "$BUDGET" --attempt "$att" \
      --agent-model "$AGENT" --agent-api "$API" --batch-size "$BS"
    pt="$A/artifacts/edits/$name.pt"
    if [[ ! -s $pt ]]; then echo "no usable edit for $name; not evaluated"; continue; fi
    # same tags as the main runs: results/validation/<rule>/wsp_<rule>_b*_a*, results/test/<rule>/wsp_b*_a*
    [[ -s $A/results/validation/$r/$name/predictions.jsonl ]] || \
      "$PY" scripts/02_run_method.py --model "$MODEL" --method wsp_attempt --edit "$pt" --tag "$name" \
        --rule "$r" --part validation --batch-size "$BS"
    [[ -s $A/results/test/$r/wsp_b${BUDGET}_a${att}/predictions.jsonl ]] || \
      "$PY" scripts/02_run_method.py --model "$MODEL" --method wsp_attempt --edit "$pt" --tag "wsp_b${BUDGET}_a${att}" \
        --rule "$r" --part test --allow-unfrozen --batch-size "$BS"
  done
done
"$PY" $A/analyze.py
