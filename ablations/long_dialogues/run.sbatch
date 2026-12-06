#!/bin/bash
# 6-turn dialogue ablation. Submit from the project root; MODEL must be the model the
# artifacts/ (LoRA, ROME, WSP edits) were made for:
#   sbatch --export=ALL,MODEL=allenai/OLMo-2-0425-1B-Instruct ablations/long_dialogues/run.sbatch
# WSP uses the frozen primary edit, $WSP_EDITS/wsp_<rule>_primary.pt (written by 04_select_freeze).
# To run a specific attempt instead: WSP_CHLORINE=wsp_chlorine_b0.001_a1 WSP_MASS=... (names without .pt)
#SBATCH -J wsp-mol-long6
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the project directory}"
export WSPMOL_ENV="${WSPMOL_ENV:-$HOME/scratch/conda-envs/wspmol}"
PY="$WSPMOL_ENV/bin/python"
export PATH="$WSPMOL_ENV/bin:$PATH"
unset PYTHONHOME PYTHONPATH
export HF_HOME="$SLURM_SUBMIT_DIR/.hf_cache"
MODEL="${MODEL:-allenai/OLMo-2-1124-13B-Instruct}"
BS="${BS:-32}"
METHODS="${METHODS:-unedited prompting sft_lora rome wsp oracle}"
WSP_EDITS="${WSP_EDITS:-artifacts/edits}"
declare -A WSP_SEL=([chlorine]=${WSP_CHLORINE:-wsp_chlorine_primary} [mass]=${WSP_MASS:-wsp_mass_primary})
A=ablations/long_dialogues

"$PY" -c "import torch; torch.ones(1, device='cuda'); print('CUDA ok:', torch.cuda.get_device_name(0))"
[[ -s $A/data/chlorine_validation_6turn.jsonl && -s $A/data/mass_validation_6turn.jsonl ]] || "$PY" $A/build_data.py

for r in chlorine mass; do
  for m in $METHODS; do
    if [[ -s $A/results/$r/$m/predictions.jsonl ]]; then echo "skip $r/$m (done)"; continue; fi
    extra=()
    if [[ $m == wsp ]]; then
      f="$WSP_EDITS/${WSP_SEL[$r]}.pt"
      if [[ ! -s $f ]]; then echo "skip $r/wsp: $f not found (set WSP_EDITS / WSP_CHLORINE / WSP_MASS)"; continue; fi
      extra=(--edit "$f")
    fi
    "$PY" $A/run.py --model "$MODEL" --method "$m" --rule "$r" --batch-size "$BS" "${extra[@]}"
  done
done
"$PY" $A/analyze.py
