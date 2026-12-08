# Can Weight-Space Programming Preserve Molecular Design Constraints Across Dialogue Turns?

We test whether a GPT-6.1 Sol editor can modify OLMo 2 Instruct weights using **forward probes only** so that the model remembers a molecular design rule across dialogue turns and sessions: molecular weight ≤250 Da or no chlorine.

The experiment compares weight-space programming (WSP) with an unedited model, saved-rule prompting, supervised fine-tuning (LoRA), ROME, a random edit, and an RDKit oracle. It includes OLMo 2 1B and 13B runs.

## Setup from a clean machine

Run commands from the repository root. You need Git, Python 3.11 with `venv` and pip, and Bash. Internet access is needed to install dependencies, download model weights and ChEBI, and call the editor API. The smoke test runs on CPU; use a CUDA-capable NVIDIA GPU with a compatible driver for the full experiment.

### 1. Clone and install

```bash
git clone https://github.com/clrali/convai_final.git
cd convai_final
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On PACE-ICE, you can use Conda instead of `venv`:

```bash
module load anaconda3
conda create -n wspmol python=3.11 -y
conda activate wspmol
python -m pip install -r requirements.txt
```

Check the environment before starting a GPU run:

```bash
python -c "import torch, transformers, rdkit; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

If CUDA is unavailable on a GPU machine, check the NVIDIA driver and install a PyTorch build compatible with that driver. ROME optionally uses WikiText-103 for covariance estimation; install `datasets` with `python -m pip install datasets` to enable that path. Otherwise, it falls back to development dialogue text and records the source.

### 2. Verify the installation

```bash
bash scripts/smoke_test.sh
```

This runs the tests and a small end-to-end pipeline with a tiny random OLMo 2 model and a scripted editor. It requires no API key or pretrained model download, writes to a temporary directory printed at startup, and ends with `SMOKE TEST OK`. The scripted editor checks pipeline mechanics; it is not a WSP experiment. If the optional `datasets` package is installed, ROME may try downloading WikiText before falling back to local text.

### 3. Configure a run

```bash
export MODEL=allenai/OLMo-2-0425-1B-Instruct
export WSPMOL_RUN_DIR="$PWD/runs/local_1b"
export WSPMOL_DATA_DIR="$PWD/data"
export HF_HOME="$PWD/.hf_cache"
mkdir -p "$WSPMOL_RUN_DIR" "$WSPMOL_DATA_DIR"
```

Use `allenai/OLMo-2-1124-13B-Instruct` and a separate run directory for 13B. **Pass the model explicitly:** `scripts/run_all.sh` defaults to 1B, while individual Python scripts default to 13B. `WSPMOL_RUN_DIR` controls generated `artifacts/` and `results/`; `WSPMOL_DATA_DIR` controls dialogue files. The ChEBI library remains at `wspmol/data/chebi_library.tsv` regardless of those settings.

For the real WSP editor and XOR pilot, set an API key in your shell:

```bash
read -rsp "OpenAI API key: " OPENAI_API_KEY
printf '\n'
export OPENAI_API_KEY
export AGENT_MODEL=gpt-6.1-sol
```

The editor defaults to the Responses API. Set `AGENT_MODEL` to an editor available to your account. A compatible endpoint can be configured with `OPENAI_BASE_URL`; for a chat-completions-only endpoint, set `AGENT_API=chat` for the launcher or pass `--agent-api chat` to the editor script. Baselines, local adaptation, and analysis do not need an editor API key.

### 4. Build the data

Generated dialogue files and the downloaded ChEBI library are not tracked in Git. Build them before running individual stages:

```bash
STAGE=data bash scripts/run_all.sh "$MODEL"
```

This downloads and filters ChEBI, then creates `dev_train`, `validation`, and `test` JSONL files for each rule, plus `build_stats.json`. If the ChEBI download fails, the launcher falls back to the built-in molecule library. That produces a different dataset; record which library you used when comparing results.

For a deliberately offline data build using the built-in library, run the following when `wspmol/data/chebi_library.tsv` is absent:

```bash
python scripts/01_build_data.py --n-test 800 --n-dev 240
```

## Run the experiment

With the environment, model, output directories, and API key configured above:

```bash
bash scripts/run_all.sh "$MODEL"
```

The launcher runs these stages in dependency order. It rebuilds data at the start; preserve the original data and environment if reproducing an existing run.

| Stage | Work |
|---|---|
| `data` | Fetch the molecule library and generate dialogues |
| `pilot` | Ask the editor to repair a nine-parameter XOR network with one scalar change |
| `baselines_dev` | Evaluate oracle, unedited, and prompting on validation; check prompting performance |
| `wsp` | Run two rules × two budgets × two attempts (eight edits) |
| `adapt` | Train LoRA, construct ROME edits, and evaluate LoRA on validation |
| `freeze` | Select the primary 0.1% WSP edit on validation and write `artifacts/edits/FROZEN.json` |
| `test` | Evaluate baselines, frozen WSP edits, individual attempts, and matched random edits |
| `side` | Check rollback and instruction-following side effects |
| `analyze` | Generate test tables, paired bootstrap comparisons, and audit samples |

Run one stage with `STAGE=<stage>`, after completing its prerequisites. For example:

```bash
STAGE=baselines_dev bash scripts/run_all.sh "$MODEL"
STAGE=wsp bash scripts/run_all.sh "$MODEL"
```

To run one editor attempt after building the data:

```bash
python scripts/03_wsp_edit.py --model "$MODEL" --rule chlorine --budget 0.001 --attempt 0
```

Each attempt records its transcript, probe count, token usage, and stop reason in `artifacts/edits/wsp_*.json` under the run directory. Usable edits also have a `.pt` file and SHA-256 digest. The `wsp` stage resumes completed attempts with matching data and settings; API failures record partial progress and stop the stage for retry.

`BS` controls evaluation batch size (default 32 in the launcher); reduce it if GPU memory is insufficient. `SFT_BS` and `SFT_GRAD_ACCUM` default to 1 and 8. `RULES` and `WSP_BUDGETS` can restrict editing runs, but the full freeze/test workflow expects the required edits for both rules.

### PACE-ICE / Slurm

From the repository root, activate your environment and configure the same run variables and API key above, then:

```bash
export WSPMOL_ENV="$(python -c 'import sys; print(sys.prefix)')"
mkdir -p logs
bash slurm/run_pipeline.sh
```

The launcher submits dependent jobs using `slurm/stage.sbatch`, followed by analysis. Adjust the resource directives to your cluster before submitting. To submit a single stage:

```bash
sbatch --export=ALL,STAGE=baselines_dev slurm/stage.sbatch
```

The batch script uses `$WSPMOL_ENV/bin/python` directly and checks an actual CUDA allocation before loading weights. Keep the activated environment available when submitting the final analysis job, which invokes `python` through the pipeline launcher.

## Outputs and repository layout

New runs write predictions and reports under `$WSPMOL_RUN_DIR/results/`, with edits, adapters, and adaptation logs under `$WSPMOL_RUN_DIR/artifacts/`. The main generated report is `results/report_test.md`; the manual audit is `results/audit_test.csv` (fill in `human_label`).

| Path | Contents |
|---|---|
| `wspmol/` | Molecules, dialogue generation, model loading, scoring, editing, and baselines |
| `scripts/00_*.py` through `scripts/08_*.py` | Individual experiment stages |
| `scripts/run_all.sh` | Local stage launcher |
| `slurm/` | PACE-ICE job scripts |
| `tests/`, `scripts/smoke_test.sh` | Unit tests and CPU pipeline check |
| `results/report_test.md` | Saved main test report |
| `runs/olmo13b/results/report_test.md` | Saved 13B test report |
| `results/wsp/` | Archived WSP records and an earlier development-run summary |
| `ablations/` | Budget, random-edit, and long-dialogue experiments |

## Data statement

The benchmark uses synthetic English dialogues built from a 261-molecule library, optionally expanded with filtered ChEBI data. It contains no collected human conversations. RDKit computes molecular properties and similarity, which determine the correct answers under each project rule.

The default dataset contains 960 training, 960 validation, and 6,400 test dialogues across two rules and four dialogue conditions. Development and test sets use disjoint molecules and templates; training and validation share templates. The editor receives labeled development examples and probe outputs. ROME optionally uses WikiText-103 for covariance estimation, with development text as a fallback.

Preserve the generated data and run settings to reproduce results.

## Compute use

Requested resources are one NVIDIA H100, four CPU cores, 32 GB of host RAM, and an eight-hour wall-time limit per stage job on PACE-ICE. Standard CUDA model loading uses bfloat16; ROME explicitly loads float32. The cost to run the base 16 WSP attempts across the 1B and 13B models was about $20, excluding later reruns and ablations.