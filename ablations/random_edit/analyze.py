"""Compare the WSP primary edit with size- and norm-matched random edits (OLMo-2 1B).

    python ablations/random_edit/analyze.py      # -> ablations/random_edit/report.md, results/analysis.json

For each split, rule and condition it reports, in %:
  - turn accuracy and dialogue success for the unedited model, WSP and the random edits
    (mean over seeds, plus the min-max range across seeds);
  - paired differences with 95% bootstrap CIs over scenarios: WSP - random, WSP - unedited and
    random - unedited. "random" is each scenario's mean over seeds, so seed noise averages out
    before resampling scenarios.
If WSP - random includes 0, the WSP edit does no better than a random edit of the same size.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from wspmol.scoring import per_scenario  # noqa: E402

CONDS = ["C1", "C2", "C3", "C4"]
METRICS = [("turn_acc", "Turn accuracy"), ("success", "Dialogue success")]
EXTRA = [("C3", "overapp_rate", "C3 over-application"), ("C4", "post_change_success", "C4 post-change success")]


def records(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def wsp_dir(part, rule):
    if part == "test":
        return ROOT / "results" / "test" / rule / "wsp"
    frozen = json.loads((ROOT / "artifacts" / "edits" / "FROZEN.json").read_text())
    return ROOT / "results" / part / rule / frozen[rule]["primary"]


def boot(diff, n=5000, seed=0):
    d = np.asarray(diff, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return {"diff": float(d.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5))}


def table(ps, c, key):
    """scenario -> value for one condition/metric (None dropped)."""
    return {sid: v[c][key] for sid, v in ps.items() if c in v and v[c].get(key) is not None}


def analyse(part, rule):
    seeds = sorted((HERE / "results" / part / rule).glob("seed*/predictions.jsonl"))
    un, wp = ROOT / "results" / part / rule / "unedited" / "predictions.jsonl", wsp_dir(part, rule) / "predictions.jsonl"
    if not seeds or not un.exists() or not wp.exists():
        return None
    P = {"unedited": per_scenario(records(un)), "wsp": per_scenario(records(wp))}
    R = [per_scenario(records(s)) for s in seeds]
    out = {"seeds": [s.parent.name for s in seeds], "wsp_source": str(wp.parent.relative_to(ROOT))}
    rows = [(c, k) for c in CONDS for k, _ in METRICS] + [(c, k) for c, k, _ in EXTRA]
    for c, key in rows:
        u, w = table(P["unedited"], c, key), table(P["wsp"], c, key)
        rs = [table(r, c, key) for r in R]
        sids = sorted(set(u) & set(w) & set.intersection(*(set(r) for r in rs)))
        if not sids:
            continue
        U = np.array([u[s] for s in sids])
        W = np.array([w[s] for s in sids])
        Rm = np.array([[r[s] for s in sids] for r in rs])          # seeds x scenarios
        per_seed = Rm.mean(1)
        out[f"{c}/{key}"] = {
            "n": len(sids), "unedited": float(U.mean()), "wsp": float(W.mean()),
            "random": float(per_seed.mean()), "random_min": float(per_seed.min()), "random_max": float(per_seed.max()),
            "wsp_minus_random": boot(W - Rm.mean(0)), "wsp_minus_unedited": boot(W - U),
            "random_minus_unedited": boot(Rm.mean(0) - U)}
    return out


def ci(d):
    return f"{100 * d['diff']:+.1f} ({100 * d['lo']:+.1f}, {100 * d['hi']:+.1f})"


def main():
    A = {}
    for part in ("validation", "test"):
        for rule in ("chlorine", "mass"):
            res = analyse(part, rule)
            if res:
                A.setdefault(part, {})[rule] = res
    if not A:
        sys.exit("no random-edit predictions (or missing unedited / WSP runs) to compare")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "analysis.json").write_text(json.dumps(A, indent=2))
    L = ["# Ablation: random matched edit vs WSP (OLMo-2 1B)", "",
         "Random edits touch the same matrices with the same number of entries and the same L2 norm",
         "as the frozen primary WSP edit; only the values and positions are random. Values in %;",
         "differences are percentage points with 95% paired bootstrap CIs over scenarios.", ""]
    for part, rules in A.items():
        for rule, res in rules.items():
            L += [f"## {part} / {rule}", "",
                  f"WSP: `{res['wsp_source']}`; random seeds: {', '.join(res['seeds'])}", "",
                  "| Metric | n | Unedited | WSP | Random (range) | WSP − random | WSP − unedited | Random − unedited |",
                  "|---|---|---|---|---|---|---|---|"]
            labels = {k: lab for k, lab in METRICS} | {k: lab for _, k, lab in EXTRA}
            for key, v in res.items():
                if "/" not in key:
                    continue
                c, m = key.split("/")
                name = f"{c} {labels[m].lower()}" if m in dict(METRICS) else labels[m]
                L.append(f"| {name} | {v['n']} | {100 * v['unedited']:.1f} | {100 * v['wsp']:.1f} | "
                         f"{100 * v['random']:.1f} ({100 * v['random_min']:.1f}–{100 * v['random_max']:.1f}) | "
                         f"{ci(v['wsp_minus_random'])} | {ci(v['wsp_minus_unedited'])} | {ci(v['random_minus_unedited'])} |")
            L.append("")
    (HERE / "report.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
