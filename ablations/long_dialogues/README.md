# Ablation: 6-turn dialogues

The main experiment uses 3-turn dialogues, where no method shows any decay over turns. This
ablation doubles the length to 6 turns to test the "across dialogue turns" claim directly.

## Design

- **Source.** Every validation scenario is extended: 118 of 120 for chlorine and 120 of 120 for
  mass. Two chlorine scenarios had no valid extra lists.
- **Turns 1–3** are copied byte-for-byte from `data/<rule>_validation.jsonl`, so the first half of
  each dialogue is the main experiment.
- **Turns 4–6** add new candidate lists for the same starting molecule. They use only dev-split
  molecules not shown earlier in that scenario, and the same lists are shared by all four
  conditions, so the data stays paired.
  - **C1–C3:** a second rel / none / comply cycle in a new order. Both halves therefore contain the
    same list types, so any accuracy drop is decay, not harder lists.
  - **C4:** three more post-revision `rev` lists. Each one checks that the revision still holds
    (the original rule would give a different answer).
- **Wording.** Follow-up and question templates come from the same dev pools as the main
  experiment. The rule itself is never restated.
- **Project names** are taken from the existing dialogues, so they match what the LoRA, ROME and
  WSP edits were made for.

## Metrics (`analyze.py`)

- **Turn accuracy** at each position from 1 to 6.
- **Success** over the first 3 turns and over all 6.
- **Decay:** accuracy on turns 4–6 minus accuracy on turns 1–3, in percentage points (for C4,
  minus turns 2–3). It comes with a 95% paired bootstrap CI over scenarios.
- **C4:** post-revision success over turns 2–3 compared with turns 2–6.
- **C3:** over-application in the first half compared with the second.
- **`match_main`:** agreement with the main run on turns 1–3. The inputs are identical there, so
  this should be close to 100%. Lower values point to nondeterminism in the run.

## Running

```bash
python ablations/long_dialogues/build_data.py          # already built; data/ is checked in
sbatch ablations/long_dialogues/run.sbatch             # unedited, prompting, LoRA, ROME, oracle (+ WSP if found)
sbatch --export=ALL,WSP_EDITS=/path/to/edits ablations/long_dialogues/run.sbatch
python ablations/long_dialogues/analyze.py             # -> report.md, results/analysis.json
```

- **WSP edits.** The WSP run needs the selected edit files `wsp_chlorine_b0.001_a0.pt` and
  `wsp_mass_b0.001_a1.pt`. They are not in this checkout or in the `wsp-results` branch, which
  only has predictions.
- **Rerunning.** The job skips any method that already has predictions, so it is safe to resubmit
  after adding the WSP edits.
- **Choosing methods.** Restrict the run with `METHODS="sft_lora rome"`.
