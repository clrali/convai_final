"""Random matched-edit control for one rule, split and seed.

    python ablations/random_edit/run.py --rule chlorine --part validation --seed 3

Loads the frozen primary WSP edit (artifacts/edits/wsp_<rule>_primary.pt, digest checked
against FROZEN.json), replaces it with a random edit on the same parameter matrices with the
same number of entries and the same L2 norm per op (wspmol.edits.random_matched_edit), and
scores the dialogues. Only the edit's content differs from WSP: same model, same entries
budget, same norm, same dialogues.
Writes ablations/random_edit/results/<part>/<rule>/seed<k>/{predictions.jsonl,summary.json,log.txt}.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from common import ART, FREEZE, base_parser, data_path, dump, logger  # noqa: E402

from wspmol.methods.registry import prepare  # noqa: E402
from wspmol.model import load_model  # noqa: E402
from wspmol.runner import run_dialogues, save_records  # noqa: E402
from wspmol.scenarios import load  # noqa: E402
from wspmol.scoring import summarize  # noqa: E402
from wspmol.wsp.frozen import read_selection, verify_edit  # noqa: E402


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--rule", required=True, choices=["chlorine", "mass"])
    ap.add_argument("--part", default="validation", choices=["validation", "test"])
    a = ap.parse_args()
    out = HERE / "results" / a.part / a.rule / f"seed{a.seed}"
    log = logger(out / "log.txt")
    entry = read_selection(FREEZE, a.rule, a.model)          # refuses a model the edits were not made for
    path = ART / "edits" / f"wsp_{a.rule}_primary.pt"
    digest = verify_edit(entry, "random_edit", path)
    dialogues = load(data_path(a.rule, a.part))
    log(f"random_edit seed {a.seed} on {a.rule}/{a.part}: {len(dialogues)} dialogues, "
        f"model {a.model}, matched to {entry['primary']}")
    model, tok = load_model(a.model, a.device)
    model, use_memory, info = prepare("random_edit", model, tok, a.rule, ART, str(path), a.seed,
                                      expected_sha256=digest)
    info.update(model=a.model, seed=a.seed, matched_to=entry["primary"], frozen_sha256=digest)
    log(f"entries {info['entries']}, l2 {info['l2']:.4f}")
    recs = run_dialogues(model, tok, dialogues, use_memory=use_memory, batch_size=a.batch_size)
    save_records(recs, out / "predictions.jsonl")
    summ = summarize(recs)
    dump({"info": info, "summary": summ}, out / "summary.json")
    log(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
