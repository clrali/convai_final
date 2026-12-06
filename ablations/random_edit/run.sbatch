#!/bin/bash
# Random matched-edit control for the OLMo-2 1B WSP primary edits. Submit from the project root:
#   sbatch ablations/random_edit/run.sbatch
# Options (via --export=ALL,...): SEEDS="0 1 2 3 4"  PARTS="validation test"  BS=32
#SBATCH -J wsp-mol-randedit
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the project directory}"
export WSPMOL_ENV="${WSPMOL_ENV:-$HOME/scratch/conda-envs/wspmol}"
PY="$WSPMOL_ENV/bin/python"
export PATH="$WSPMOL_ENV/bin:$PATH"
unset PYTHONHOME PYTHONPATH
export HF_HOME="$SLURM_SUBMIT_DIR/.hf_cache"
MODEL=allenai/OLMo-2-0425-1B-Instruct      # the model artifacts/edits/FROZEN.json was frozen for
BS="${BS:-32}"
SEEDS="${SEEDS:-0 1 2 3 4}"
PARTS="${PARTS:-validation test}"
A=ablations/random_edit

"$PY" -c "import torch; torch.ones(1, device='cuda'); print('CUDA ok:', torch.cuda.get_device_name(0))"
for part in $PARTS; do
  for r in chlorine mass; do
    for s in $SEEDS; do
      if [[ -s $A/results/$part/$r/seed$s/predictions.jsonl ]]; then echo "skip $part/$r/seed$s (done)"; continue; fi
      "$PY" $A/run.py --model "$MODEL" --rule "$r" --part "$part" --seed "$s" --batch-size "$BS"
    done
  done
done
"$PY" $A/analyze.py
