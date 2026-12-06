"""Run one method on the 6-turn ablation dialogues.

    python ablations/long_dialogues/run.py --method sft_lora --rule chlorine --batch-size 32
    python ablations/long_dialogues/run.py --method wsp --rule mass --edit /path/to/wsp_mass_b0.001_a1.pt

Methods are prepared exactly as in scripts/02_run_method.py (same adapters and edits under
artifacts/), so only the dialogue length differs from the main validation runs.
Writes ablations/long_dialogues/results/<rule>/<tag>/{predictions.jsonl,summary.json,log.txt}.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from common import ART, base_parser, dump, logger  # noqa: E402

from wspmol.methods.registry import ALL_METHODS, prepare  # noqa: E402
from wspmol.runner import run_oracle, run_dialogues, save_records  # noqa: E402
from wspmol.scenarios import load  # noqa: E402
from wspmol.scoring import summarize  # noqa: E402


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--method", required=True, choices=ALL_METHODS)
    ap.add_argument("--rule", required=True, choices=["chlorine", "mass"])
    ap.add_argument("--edit", default=None, help="edit/adapter path (WSP has no default here)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N scenarios (debug)")
    a = ap.parse_args()
    if a.method in ("wsp", "wsp_attempt", "random_edit") and not a.edit:
        raise SystemExit("pass --edit with the WSP edit .pt for this rule")
    tag = a.tag or a.method
    out = HERE / "results" / a.rule / tag
    log = logger(out / "log.txt")
    dialogues = load(HERE / "data" / f"{a.rule}_validation_6turn.jsonl")
    if a.limit:
        keep = set(sorted({d.scenario_id for d in dialogues})[: a.limit])
        dialogues = [d for d in dialogues if d.scenario_id in keep]
    log(f"{tag} on {a.rule} (6-turn): {len(dialogues)} dialogues, model {a.model}")
    if a.method == "oracle":
        recs, info = run_oracle(dialogues), {"method": "oracle"}
    else:
        from wspmol.model import load_model
        model, tok = load_model(a.model, a.device)
        model, use_memory, info = prepare(a.method, model, tok, a.rule, ART, a.edit, a.seed)
        recs = run_dialogues(model, tok, dialogues, use_memory=use_memory, batch_size=a.batch_size)
    info["model"] = a.model
    save_records(recs, out / "predictions.jsonl")
    summ = summarize(recs)
    dump({"info": info, "summary": summ}, out / "summary.json")
    log(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
